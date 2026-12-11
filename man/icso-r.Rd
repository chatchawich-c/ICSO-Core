\name{icso-r}
\alias{icso_step_5stage_r}
\alias{chatterjee_xi_r}
\alias{fast_theil_sen_r}
\alias{rank_e_process_r}
\alias{project_conservation_r}
\title{ICSO Pure-Rust Nonparametric and 5-Stage Sheaf-Operator Kernels}
\description{
R bindings (via extendr) to the Pure-Rust \code{icso-core}, \code{icso-op}, and
\code{icso-stats} kernels for 5-stage causal sheaf processing, Chatterjee rank
correlation, Fast Theil-Sen regression, Rank e-Processes, and box-simplex
conservation projection.
}
\usage{
icso_step_5stage_r(signal, edge_u, edge_v, edge_w, d_diag, rank_u = 0.5)
chatterjee_xi_r(x, y)
fast_theil_sen_r(x, y)
rank_e_process_r(ranks_u, lambda_bet = 0.75, alpha = 0.05)
project_conservation_r(x, target_sum = 1.0)
}
\arguments{
\item{signal}{Numeric vector of node values.}
\item{edge_u}{Integer vector of 0-based source node indices.}
\item{edge_v}{Integer vector of 0-based target node indices.}
\item{edge_w}{Numeric vector of non-negative edge weights.}
\item{d_diag}{Numeric vector of diagonal weights.}
\item{rank_u}{Scalar normalized conformal rank in [0, 1].}
\item{x}{Numeric vector.}
\item{y}{Numeric vector of the same length as \code{x}.}
\item{ranks_u}{Numeric vector of normalized ranks in [0, 1].}
\item{lambda_bet}{Betting parameter in [-1.99, 1.99].}
\item{alpha}{Target Type-I error level in (0, 1).}
\item{target_sum}{Target conservation sum.}
}
\value{
Lists or numeric vectors returned from the Pure-Rust ICSO kernels.
}
\examples{
\dontrun{
res <- project_conservation_r(c(0.8, 0.7, -0.2, 0.5), target_sum = 1.0)
sum(res)
}
}
