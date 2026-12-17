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

pontryagin_shadow_derate_r <- function(p_nom, lambda_shadow, thermal_sens, p_min = 0.0, p_max = 1.0) {
  .Call(
    wrap__pontryagin_shadow_derate_r,
    as.double(p_nom),
    as.double(lambda_shadow),
    as.double(thermal_sens),
    as.double(p_min),
    as.double(p_max)
  )
}

thermal_zoh_cbf_project_r <- function(u_nom, temp_curr_k, temp_max_k, temp_amb_nom_k, delta_amb_k, a_decay, b_gain, eps_fp = 1e-7) {
  .Call(
    wrap__thermal_zoh_cbf_project_r,
    as.double(u_nom),
    as.double(temp_curr_k),
    as.double(temp_max_k),
    as.double(temp_amb_nom_k),
    as.double(delta_amb_k),
    as.double(a_decay),
    as.double(b_gain),
    as.double(eps_fp)
  )
}

fk_network_margin_r <- function(delta_fk, lambda1_k = 0.0) {
  .Call(wrap__fk_network_margin_r, as.double(delta_fk), as.double(lambda1_k))
}

pi_cons_fk_clamp_r <- function(theta, theta_safe = 0.85) {
  .Call(wrap__pi_cons_fk_clamp_r, as.double(theta), as.double(theta_safe))
}
