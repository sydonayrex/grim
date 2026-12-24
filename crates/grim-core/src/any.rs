//! Object-safe ownership transfer out of boxed trait objects.
//!
//! `Any` can only be reached by reference (`as_any(&self)`), so moving a
//! `Box<dyn Trait>` back to its concrete type used to need a raw-pointer
//! round trip (`Box::into_raw` + `Box::from_raw`) after a separate
//! `downcast_ref` check. [`IntoAny`] makes the move typed: the box is
//! consumed and handed over as `Box<dyn Any>`, which owns the same value.

/// Move a boxed trait object into `Box<dyn Any>` so it can be downcast by
/// value instead of through raw pointers.
///
/// Object-safe by construction: the receiver is `Box<Self>`, so a
/// `Box<dyn Trait>` can call it through the vtable when `IntoAny` is a
/// supertrait of `Trait`.
pub trait IntoAny {
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any>;
}

/// Every sized `'static` type already is `Any`; this impl is what the
/// concrete model's vtable entry dispatches to.
impl<T: std::any::Any> IntoAny for T {
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Stand-in for the CLI's `Box<dyn CausalLm>`: an object-safe trait with
    /// `IntoAny` as a supertrait, exactly the shape the real trait has.
    trait Carrier: IntoAny {
        fn value(&self) -> u32;
    }

    struct Concrete(u32);

    impl Carrier for Concrete {
        fn value(&self) -> u32 {
            self.0
        }
    }

    #[test]
    fn into_any_moves_a_boxed_object_to_its_concrete_type() {
        let boxed: Box<dyn Carrier> = Box::new(Concrete(7));
        let any = boxed.into_any();
        let back = any.downcast::<Concrete>().expect("concrete type preserved");
        assert_eq!(back.value(), 7);
    }

    #[test]
    fn into_any_wrong_downcast_is_an_error_not_a_crash() {
        let boxed: Box<dyn Carrier> = Box::new(Concrete(1));
        let any = boxed.into_any();
        assert!(any.downcast::<u64>().is_err());
    }
}
