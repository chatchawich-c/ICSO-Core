# Generated wrappers for extendr-compiled ICSO kernels
icso_step_5stage_r <- function(signal, edge_u, edge_v, edge_w, d_diag, rank_u = 0.5) {
  .Call(
    wrap__icso_step_5stage_r,
    as.double(signal),
    as.integer(edge_u),
    as.integer(edge_v),
    as.double(edge_w),
    as.double(d_diag),
    as.double(rank_u)
  )
}

chatterjee_xi_r <- function(x, y) {
  .Call(wrap__chatterjee_xi_r, as.double(x), as.double(y))
}

fast_theil_sen_r <- function(x, y) {
  .Call(wrap__fast_theil_sen_r, as.double(x), as.double(y))
}

rank_e_process_r <- function(ranks_u, lambda_bet = 0.75, alpha = 0.05) {
  .Call(wrap__rank_e_process_r, as.double(ranks_u), as.double(lambda_bet), as.double(alpha))
}

project_conservation_r <- function(x, target_sum = 1.0) {
  .Call(wrap__project_conservation_r, as.double(x), as.double(target_sum))
}
