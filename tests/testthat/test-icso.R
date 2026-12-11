test_that("project_conservation_r preserves target sum", {
  out <- project_conservation_r(c(0.8, 0.7, -0.2, 0.5), target_sum = 1.0)
  expect_equal(sum(out), 1.0, tolerance = 1e-4)
  expect_true(all(out >= -1e-6 & out <= 1.0 + 1e-6))
})

test_that("chatterjee_xi_r detects monotone dependence", {
  x <- seq(-3, 3, length.out = 32)
  xi <- chatterjee_xi_r(x, sin(x))
  expect_gt(xi, 0.7)
})

test_that("fast_theil_sen_r resists outliers", {
  x <- 1:10
  y <- 2 * x + 1
  y[2] <- 500
  y[8] <- -300
  coef <- fast_theil_sen_r(x, y)
  expect_equal(coef[1], 2.0, tolerance = 0.25)
})

test_that("rank_e_process_r and icso_step_5stage_r execute cleanly", {
  ep <- rank_e_process_r(rep(0.5, 10), lambda_bet = 0.75, alpha = 0.05)
  expect_false(ep$rejected)

  step <- icso_step_5stage_r(
    c(0.4, 0.8, 1.2, 0.6),
    c(0L, 1L),
    c(1L, 2L),
    c(0.5, 0.5),
    c(1.0, 1.0, 1.0, 1.0),
    rank_u = 0.4
  )
  expect_equal(step$conserved_sum, 1.0, tolerance = 1e-4)
})
