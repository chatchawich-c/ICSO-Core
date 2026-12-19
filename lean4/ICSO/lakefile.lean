import Lake
open Lake DSL

package «ICSO» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib «ICSO» where
  srcDir := ".."
  roots := #[`ICSO.VilleAndSafety, `ICSO.IntegerLifting]
