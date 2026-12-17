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

lyapunov_margin_r <- function(a_flat, q_flat, dim) {
  .Call(wrap__lyapunov_margin_r, as.double(a_flat), as.double(q_flat), as.integer(dim))
}

certified_log_e_process_r <- function(ranks_u, lambda_bet = 0.75, alpha = 0.05) {
  .Call(wrap__certified_log_e_process_r, as.double(ranks_u), as.double(lambda_bet), as.double(alpha))
}

tightened_safe_projection_r <- function(x, target_sum = 1.0, eps_fp = 1e-5) {
  .Call(wrap__tightened_safe_projection_r, as.double(x), as.double(target_sum), as.double(eps_fp))
}

ph_avf_step_r <- function(z_k, j_flat, r_diag = 0.0, dt = 0.01) {
  .Call(wrap__ph_avf_step_r, as.double(z_k), as.double(j_flat), as.double(r_diag), as.double(dt))
}

antipodal_coincidence_r <- function(left, right) {
  .Call(wrap__antipodal_coincidence_r, as.double(left), as.double(right))
}
