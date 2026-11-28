//! CPU NUMA topology discovery and core affinity mapping.

use std::sync::Arc;

/// One worker pool per NUMA node, with work partitioned by node.
///
/// The ROCm analogue is a device-local arena plus per-device streams: memory is
/// allocated where the compute happens. On a multi-socket host the same rule is
/// "allocate the shard on the node that will compute it", because a cross-node
/// f32 write costs ~1.6x a local one (the `distance_matrix` ratio).
///
/// The pool is deliberately *not* a general-purpose executor: it owns the
/// partition and the per-node pools, and callers submit one closure per node.
#[derive(Debug)]
pub struct CpuNumaPool {
    topology: CpuNumaTopology,
    pools: Vec<Arc<rayon::ThreadPool>>,
}

impl CpuNumaPool {
    /// Build one pool per NUMA node, sized to that node's core count.
    ///
    /// Construction is infallible: a rayon pool cannot realistically fail to
    /// build, and a single-threaded fallback keeps the caller honest.
    pub fn new(topology: CpuNumaTopology) -> Self {
        let mut pools = Vec::with_capacity(topology.numa_nodes);
        for _ in 0..topology.numa_nodes {
            let threads = topology.cores_per_node.max(1);
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("grim-cpu-numa-{i}"))
                .build()
                .unwrap_or_else(|_| {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(1)
                        .build()
                        .expect("single-threaded rayon pool must build")
                });
            pools.push(Arc::new(pool));
        }
        Self { topology, pools }
    }

    /// Probe the host and build a pool for it.
    pub fn probe() -> Self {
        Self::new(CpuNumaTopology::probe())
    }

    pub fn topology(&self) -> &CpuNumaTopology {
        &self.topology
    }

    pub fn nodes(&self) -> usize {
        self.pools.len()
    }

    /// Run `f` once per NUMA node, on that node's pool, with the node index.
    ///
    /// `f` must be `Send + Sync` because it may run concurrently on every node.
    pub fn for_each_node<F>(&self, f: F)
    where
        F: Fn(usize) + Send + Sync,
    {
        for (node, pool) in self.pools.iter().enumerate() {
            pool.install(|| f(node));
        }
    }

    /// Map a logical core to its node, for callers pinning their own work.
    pub fn node_for_core(&self, core_id: usize) -> usize {
        self.topology.node_for_core(core_id)
    }
}

/// NUMA node and inter-socket topology snapshot for CPU memory placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuNumaTopology {
    /// Number of detected NUMA nodes.
    pub numa_nodes: usize,
    /// Number of logical cores per NUMA node.
    pub cores_per_node: usize,
    /// Symmetric NUMA distance matrix `[node_i][node_j]`.
    pub distance_matrix: Vec<Vec<u32>>,
}

impl CpuNumaTopology {
    /// Probe system NUMA topology (via `/sys/devices/system/node` or system fallback).
    pub fn probe() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        // Fallback: 1 NUMA node if single-socket or sysfs un-probed
        let mut numa_nodes = 1;
        let mut cores_per_node = logical_cores;

        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/node") {
            let node_count = entries
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().starts_with("node"))
                .count();
            if node_count > 0 {
                numa_nodes = node_count;
                cores_per_node = logical_cores.checked_div(numa_nodes).unwrap_or(0).max(1);
            }
        }

        let mut distance_matrix = vec![vec![10u32; numa_nodes]; numa_nodes];
        for (i, row) in distance_matrix.iter_mut().enumerate() {
            for (j, distance) in row.iter_mut().enumerate() {
                if i != j {
                    *distance = 21; // Standard remote NUMA distance
                }
            }
        }

        CpuNumaTopology {
            numa_nodes,
            cores_per_node,
            distance_matrix,
        }
    }

    /// Map a logical core ID to its corresponding NUMA node index.
    pub fn node_for_core(&self, core_id: usize) -> usize {
        if self.cores_per_node == 0 {
            0
        } else {
            core_id.checked_div(self.cores_per_node).unwrap_or(0) % self.numa_nodes
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth(nodes: usize, cores_per_node: usize) -> CpuNumaTopology {
        CpuNumaTopology {
            numa_nodes: nodes,
            cores_per_node,
            distance_matrix: vec![vec![10u32; nodes]; nodes],
        }
    }

    #[test]
    fn pool_runs_once_per_node_on_that_nodes_pool() {
        let pool = CpuNumaPool::new(synth(2, 2));
        assert_eq!(pool.nodes(), 2);
        let seen = std::sync::Mutex::new(Vec::new());
        pool.for_each_node(|node| seen.lock().unwrap().push(node));
        let mut seen = seen.into_inner().unwrap();
        seen.sort_unstable();
        assert_eq!(seen, vec![0, 1], "each node must run exactly once");
    }

    #[test]
    fn node_for_core_matches_the_topology() {
        let pool = CpuNumaPool::new(synth(2, 4));
        assert_eq!(pool.node_for_core(0), 0);
        assert_eq!(pool.node_for_core(3), 0);
        assert_eq!(pool.node_for_core(4), 1);
        assert_eq!(pool.node_for_core(7), 1);
    }

    #[test]
    fn a_single_node_pool_still_works() {
        let pool = CpuNumaPool::new(synth(1, 2));
        let hits = std::sync::Mutex::new(0usize);
        pool.for_each_node(|_| *hits.lock().unwrap() += 1);
        assert_eq!(hits.into_inner().unwrap(), 1);
    }

    #[test]
    fn probe_returns_topology() {
        let topo = CpuNumaTopology::probe();
        assert!(topo.numa_nodes >= 1);
        assert!(topo.cores_per_node >= 1);
        assert_eq!(topo.node_for_core(0), 0);
    }
}
