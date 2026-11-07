
    with forward as (
         select
            optimized W(4,3)::float@tensor,
            optimized b(3)::float@tensor,
            (add(matmul(cat(sl, sw, pl, pw), W), b)) as logits,
            target
         from iris
    )
    select * from optimized(src=forward, loss=cross_entropy(logits, target), max_epoch=20, lr=0.05, batch_size=10)
