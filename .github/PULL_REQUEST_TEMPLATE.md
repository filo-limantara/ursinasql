## Summary
<!-- Briefly describe what this pull request changes and why. -->

## Area
- [ ] Core SQL / Grammar (`ursinasql.lark` / transpiler)
- [ ] Differentiable ML / Autograd / SSA Compiler (`ursina_torch`)
- [ ] FOL / Bounded HOL / Fuzzy Logic
- [ ] UrsiRAG / Retrieval / Embeddings
- [ ] Documentation / Notebooks / Tests
- [ ] Other: <!-- describe -->

## Verification Checklist
- [ ] Added or updated minimal tests covering the change.
- [ ] For continuous/differentiable operators: verified `.backward()` produces finite, non-zero gradients where expected.
- [ ] For discrete/crisp operators: verified sibling gradients remain intact.
- [ ] Confirmed no secrets, `.env` files, local absolute paths, or private datasets are included.
- [ ] Verified changes are compatible with `CONTRIBUTING.md` and the **UrsinaSQL Source-Available License** (`LICENSE.md`).
