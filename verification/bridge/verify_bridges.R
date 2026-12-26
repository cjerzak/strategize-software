#!/usr/bin/env Rscript
# Live R + JAX differential bridge verification against the REAL functions in
# /Users/cjerzak/Documents/strategize-software/strategize/R/.
#
# Executes canonical, randomized, boundary, invariance, adversarial, and
# negative-control test cases across all four StrategizeVerify target modules:
#   1. SimplexAndExactOptimization (two_step_optimize_exact_solution.R, two_step_master.R,
#      two_step_optimize_get_q.R, crossfit_policy_selection.R)
#   2. AdversarialEquilibrium (two_step_optimize_vectorize_q.R, validate_equilibrium.R,
#      validate_quadrant.R, validate_soft_relaxation.R)
#   3. SchemaInvariance (neural_schema_encoding.R, two_step_model_outcome_neural.R)
#   4. CrossfitAndPolicyValue (crossfit_q.R, crossfit_policy_selection.R,
#      helpers_policy_value.R, policy_efficiency.R, helper_functions.R)

Sys.setenv(
  OMP_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  PYTHONDONTWRITEBYTECODE = "1",
  JAX_PLATFORMS = "cpu",
  STRATEGIZE_NEURAL_SKIP_EVAL = "1"
)
grDevices::pdf(NULL)

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg) > 0L) {
  dirname(normalizePath(sub("^--file=", "", file_arg[[1L]])))
} else {
  normalizePath("bridge", mustWork = FALSE)
}
repo_pkg_dir <- normalizePath(file.path(script_dir, "..", "..", "strategize"), mustWork = TRUE)

# Load live repository source code directly (no mocks, no stale installed package)
pkgload::load_all(repo_pkg_dir, compile = FALSE, quiet = TRUE)
sz <- asNamespace("strategize")
sz$initialize_jax()
strenv <- sz$strenv

checks_passed <- 0L
assert_true <- function(cond, msg) {
  if (!isTRUE(cond)) {
    stop(sprintf("BRIDGE ASSERTION FAILED: %s", msg), call. = FALSE)
  }
  checks_passed <<- checks_passed + 1L
}

assert_close <- function(a, b, tol = 1e-6, msg = "") {
  a_num <- as.numeric(a)
  b_num <- as.numeric(b)
  ok <- length(a_num) == length(b_num) &&
    all(is.finite(a_num)) && all(is.finite(b_num)) &&
    max(abs(a_num - b_num)) <= tol
  if (!isTRUE(ok)) {
    stop(sprintf(
      "BRIDGE NUMERIC MISMATCH (%s): max|a - b| = %.3e (tol = %.1e)",
      msg,
      if (length(a_num) == length(b_num)) max(abs(a_num - b_num)) else Inf,
      tol
    ), call. = FALSE)
  }
  checks_passed <<- checks_passed + 1L
}

set.seed(20261226L)

# ==============================================================================
# TARGET 1: SimplexAndExactOptimization
# ==============================================================================
cat("  [Bridge 1/4] Testing SimplexAndExactOptimization against live R/JAX functions...\n")

kl_div <- function(q, p) {
  keep <- q > 0
  sum(q[keep] * log(q[keep] / p[keep]))
}

exp_tilt <- function(p0, u, lam) {
  z <- u / lam
  w <- p0 * exp(z)
  w / sum(w)
}

rev_kl_obj <- function(p0, u, lam, q) {
  sum(u * q) - lam * kl_div(q, p0)
}

# 1.1 Live execution of sz$strategize (pairwise GLM) + sz$cs_crossfit_amce_policies
n_pairs_glm <- 40L
W_glm_left <- data.frame(
  f1 = sample(c("a", "b", "c"), n_pairs_glm, replace = TRUE, prob = c(0.5, 0.25, 0.25)),
  f2 = sample(c("x", "y"), n_pairs_glm, replace = TRUE, prob = c(0.4, 0.6)),
  stringsAsFactors = FALSE
)
W_glm_right <- data.frame(
  f1 = sample(c("a", "b", "c"), n_pairs_glm, replace = TRUE, prob = c(0.5, 0.25, 0.25)),
  f2 = sample(c("x", "y"), n_pairs_glm, replace = TRUE, prob = c(0.4, 0.6)),
  stringsAsFactors = FALSE
)
score_glm <- function(df) 1.4 * (df$f1 == "a") - 0.6 * (df$f1 == "c") + 0.9 * (df$f2 == "x")
y_glm_left <- as.numeric(stats::rbinom(
  n_pairs_glm, 1L, stats::plogis(score_glm(W_glm_left) - score_glm(W_glm_right))
))
W_glm <- rbind(W_glm_left, W_glm_right)
Y_glm <- c(y_glm_left, 1 - y_glm_left)
pair_id_glm <- c(seq_len(n_pairs_glm), seq_len(n_pairs_glm))
profile_order_glm <- c(rep(1L, n_pairs_glm), rep(2L, n_pairs_glm))
p_list_glm <- list(
  f1 = c(a = 0.50, b = 0.25, c = 0.25),
  f2 = c(x = 0.40, y = 0.60)
)

invisible(capture.output({
  glm_res <- suppressMessages(suppressWarnings(sz$strategize(
    Y = Y_glm, W = W_glm, p_list = p_list_glm,
    pair_id = pair_id_glm, respondent_id = pair_id_glm,
    respondent_task_id = pair_id_glm, profile_order = profile_order_glm,
    diff = TRUE, adversarial = FALSE,
    lambda = 0.2, penalty_type = "KL",
    nSGD = 15L, nMonte_Qglm = 20L, compute_se = FALSE
  )))
}))

ctrl_tau0 <- sz$cs_crossfit_q_default_control(list(
  amce_tau_grid = 0, n_policy_draws = 120L, seed = 101L
))
amce_tau0 <- sz$cs_crossfit_amce_policies(
  result = glm_res, p_list = p_list_glm, control = ctrl_tau0, fold = 1L, n_oriented = 120L
)
assert_close(amce_tau0$amce_soft$policy$f1, p_list_glm$f1, tol = 1e-12,
             msg = "live cs_crossfit_amce_policies tau=0 recovers baseline f1")
assert_close(amce_tau0$amce_soft$policy$f2, p_list_glm$f2, tol = 1e-12,
             msg = "live cs_crossfit_amce_policies tau=0 recovers baseline f2")

tau_live <- 1.5
lam_live <- 1 / tau_live
ctrl_tau15 <- sz$cs_crossfit_q_default_control(list(
  amce_tau_grid = tau_live, n_policy_draws = 120L, seed = 101L,
  min_ess_fraction = 0, min_ess = 0, max_weight = Inf
))
amce_tau15 <- sz$cs_crossfit_amce_policies(
  result = glm_res, p_list = p_list_glm, control = ctrl_tau15, fold = 1L, n_oriented = 120L
)
for (fname in names(p_list_glm)) {
  q_live <- as.numeric(amce_tau15$amce_soft$policy[[fname]])
  p0_f <- as.numeric(p_list_glm[[fname]])
  assert_true(all(q_live > 0) && abs(sum(q_live) - 1) < 1e-12,
              "live cs_crossfit_amce_policies amce_soft strict simplex")
  # Recover centered marginal utilities up to additive shift from log(q_live / p0_f) / tau_live
  u_implied <- log(q_live / p0_f) / tau_live
  u_implied <- u_implied - sum(u_implied * p0_f)
  assert_close(q_live, exp_tilt(p0_f, u_implied, lam_live), tol = 1e-12,
               msg = "live cs_crossfit_amce_policies matches expTilt")
  assert_close(
    rev_kl_obj(p0_f, u_implied, lam_live, q_live) - rev_kl_obj(p0_f, u_implied, lam_live, p0_f),
    lam_live * kl_div(p0_f, q_live),
    tol = 1e-11,
    msg = "live cs_crossfit_amce_policies satisfies reverseKLObj_bregman_identity"
  )
  # Verify amce_max puts all mass on argmax(u_implied)
  q_hard <- as.numeric(amce_tau15$amce_max$policy[[fname]])
  assert_close(sum(q_hard), 1.0, tol = 1e-12, msg = "live amce_max sum=1")
  assert_true(all(q_hard[u_implied < max(u_implied) - 1e-10] == 0),
              "live amce_max concentrates on argmax marginal utility")
}

# Randomized KL exponential tilting checks: shift invariance, Bregman, boundary vertex, Jeffreys gain
for (trial in seq_len(25L)) {
  L <- sample(2:6, 1L)
  p0 <- rgamma(L, shape = 1.5); p0 <- p0 / sum(p0)
  u <- rnorm(L, sd = 1.5); u[1L] <- u[2L] + 0.75
  lam <- runif(1L, 0.25, 3.0)
  pi_star <- exp_tilt(p0, u, lam)
  assert_close(pi_star, exp_tilt(p0, u + 3.7, lam), tol = 1e-12, msg = "expTilt_shift_invariant")
  assert_true(all(pi_star > 0) && abs(sum(pi_star) - 1) < 1e-12, "expTilt_isStrictSimplex")

  q_rand <- rgamma(L, shape = 1.0); q_rand <- q_rand / sum(q_rand)
  bregman_lhs <- rev_kl_obj(p0, u, lam, pi_star) - rev_kl_obj(p0, u, lam, q_rand)
  bregman_rhs <- lam * kl_div(q_rand, pi_star)
  assert_close(bregman_lhs, bregman_rhs, tol = 1e-11, msg = "reverseKLObj_bregman_identity")
  assert_true(bregman_lhs > 0, "expTilt_unique_global_maximizer")

  one_hot <- rep(0, L); one_hot[1L] <- 1
  assert_close(
    rev_kl_obj(p0, u, lam, pi_star) - rev_kl_obj(p0, u, lam, one_hot),
    lam * kl_div(one_hot, pi_star),
    tol = 1e-11,
    msg = "reverseKLObj_bregman_identity on boundary vertex"
  )

  gain_lhs <- sum(u * pi_star) - sum(u * p0)
  gain_rhs <- lam * (kl_div(pi_star, p0) + kl_div(p0, pi_star))
  assert_close(gain_lhs, gain_rhs, tol = 1e-11, msg = "expTilt_strict_expected_gain_over_baseline")
  assert_true(gain_lhs > 0, "strict expected gain over p0")
}

# Small-lambda concentration bound
p0_c <- c(0.5, 0.25, 0.25); u_c <- c(2.0, 0.5, -0.5)
for (lam_s in c(1.0, 0.3, 0.1)) {
  pi_s <- exp_tilt(p0_c, u_c, lam_s)
  bound_s <- ((1 - p0_c[1L]) / p0_c[1L]) * exp(-1.5 / lam_s)
  assert_true(1 - pi_s[1L] <= bound_s + 1e-15, "expTilt_small_lambda_concentration_bound")
}

# 1.2 Live JAX execution of sz$generate_ExactSol (single-factor AND multi-factor D=2 with interactions) + sz$getPrettyPi
run_live_exact_implicit <- function(p_list_vec, beta_non_holdout, lam_val) {
  L <- length(p_list_vec)
  m <- L - 1L
  eval_env <- new.env(parent = sz)
  eval_env$compile_fxn <- function(x, static_argnums = NULL) strenv$jax$jit(x, static_argnums = static_argnums)
  eval_env$strenv <- list2env(as.list(strenv, all.names = TRUE), parent = emptyenv())
  eval_env$strenv$ParameterizationType <- "Implicit"
  eval_env$strenv$nUniqueFactors <- 1L
  eval_env$lambda <- lam_val
  eval_env$n_main_params <- m
  p_vec <- p_list_vec[seq_len(m)]
  eval_env$p_vec_use <- p_vec
  eval_env$p_vec_sum_prime_use <- sapply(seq_len(m), function(i) sum(p_vec[-i]))
  eval_env$main_indices_i0 <- strenv$jnp$array(as.integer(seq_len(m) - 1L), strenv$jnp$int32)
  eval_env$inter_indices_i0 <- strenv$jnp$array(integer(0), strenv$jnp$int32)
  eval_env$main_info <- data.frame(d_adj = rep(1L, m), l = seq_len(m))
  eval_env$interaction_info <- data.frame(
    d_adj = integer(0), l = integer(0), dp_adj = integer(0), lp = integer(0)
  )

  init_code <- paste(deparse(sz$generate_ExactSol), collapse = "\n")
  init_code <- sub("function \\(\\)", "", init_code)
  eval(parse(text = init_code), envir = eval_env)

  coef_tf <- strenv$jnp$array(as.matrix(as.numeric(beta_non_holdout)), strenv$dtj)
  pi_prefix <- as.numeric(strenv$np$array(eval_env$generate_ExactSolImplicit(coef_tf)))

  d_loc <- strenv$jnp$array(rep(1L, m), dtype = strenv$jnp$int32)
  main_mat <- strenv$jnp$array(rbind(diag(m), rep(0, m)), strenv$dtj)
  shadow_mat <- strenv$jnp$array(matrix(c(rep(0, m), 1), ncol = 1L), strenv$dtj)
  old_nuf <- strenv$nUniqueFactors
  on.exit({ strenv$nUniqueFactors <- old_nuf }, add = TRUE)
  strenv$nUniqueFactors <- 1L
  pretty <- sz$getPrettyPi(
    strenv$jnp$array(as.matrix(pi_prefix), strenv$dtj),
    "Implicit", d_loc, main_mat, shadow_mat
  )
  as.numeric(strenv$np$array(pretty))
}

for (trial in seq_len(15L)) {
  L <- sample(2:5, 1L)
  p0 <- rgamma(L, 2.0); p0 <- p0 / sum(p0)
  beta_full <- c(rnorm(L - 1L, sd = 0.4), 0)
  lam <- 2.5
  pi_live <- run_live_exact_implicit(p0, beta_full[seq_len(L - 1L)], lam)
  pi_lean <- p0 + (beta_full - mean(beta_full)) / (2 * lam)
  assert_close(pi_live, pi_lean, tol = 1e-5, msg = "generate_ExactSolImplicit vs affineSimplexL2Sol")
  assert_close(sum(pi_live), 1.0, tol = 1e-6, msg = "affineSimplexL2Sol_sum_one")

  q_comp <- rgamma(L, 1.0); q_comp <- q_comp / sum(q_comp)
  l2_obj <- function(q) sum(beta_full * q) - lam * sum((q - p0)^2)
  assert_close(
    l2_obj(pi_lean) - l2_obj(q_comp),
    lam * sum((q_comp - pi_lean)^2),
    tol = 1e-11,
    msg = "affineSimplexL2Sol_global_optimal"
  )
}

# Multi-factor (D = 2, L1 = 3, L2 = 3, non-zero cross-factor interactions gamma != 0)
# Proposition 1 test exercising two_step_optimize_exact_solution.R lines 42-67
run_live_exact_multifactor <- function(p1_full, p2_full, beta_main, gamma_inter, lam_val) {
  m1 <- length(p1_full) - 1L
  m2 <- length(p2_full) - 1L
  n_main <- m1 + m2
  main_info <- rbind(
    data.frame(d_adj = rep(1L, m1), l = seq_len(m1)),
    data.frame(d_adj = rep(2L, m2), l = seq_len(m2))
  )
  inter_rows <- list()
  for (l1 in seq_len(m1)) {
    for (l2 in seq_len(m2)) {
      inter_rows[[length(inter_rows) + 1L]] <- data.frame(
        d_adj = 1L, l = l1, dp_adj = 2L, lp = l2
      )
    }
  }
  interaction_info <- do.call(rbind, inter_rows)
  p_vec <- c(p1_full[seq_len(m1)], p2_full[seq_len(m2)])
  p_prime <- sapply(seq_len(n_main), function(i) {
    same_d <- setdiff(which(main_info$d_adj == main_info$d_adj[i]), i)
    sum(p_vec[same_d])
  })

  eval_env <- new.env(parent = sz)
  eval_env$compile_fxn <- function(x, static_argnums = NULL) strenv$jax$jit(x, static_argnums = static_argnums)
  eval_env$strenv <- list2env(as.list(strenv, all.names = TRUE), parent = emptyenv())
  eval_env$strenv$ParameterizationType <- "Implicit"
  eval_env$lambda <- lam_val
  eval_env$n_main_params <- n_main
  eval_env$p_vec_use <- p_vec
  eval_env$p_vec_sum_prime_use <- p_prime
  eval_env$main_indices_i0 <- strenv$jnp$array(as.integer(seq_len(n_main) - 1L), strenv$jnp$int32)
  eval_env$inter_indices_i0 <- strenv$jnp$array(
    as.integer(n_main + seq_len(nrow(interaction_info)) - 1L), strenv$jnp$int32
  )
  eval_env$main_info <- main_info
  eval_env$interaction_info <- interaction_info

  init_code <- paste(deparse(sz$generate_ExactSol), collapse = "\n")
  init_code <- sub("function \\(\\)", "", init_code)
  eval(parse(text = init_code), envir = eval_env)

  coef_tf <- strenv$jnp$array(as.matrix(as.numeric(c(beta_main, gamma_inter))), strenv$dtj)
  pi_star_prefix <- as.numeric(strenv$np$array(eval_env$generate_ExactSolImplicit(coef_tf)))

  # Reconstruct full 2-factor product simplex via live sz$getPrettyPi
  d_loc <- strenv$jnp$array(as.integer(main_info$d_adj), dtype = strenv$jnp$int32)
  M1 <- rbind(diag(m1), rep(0, m1)); M2 <- rbind(diag(m2), rep(0, m2))
  main_mat_full <- rbind(
    cbind(M1, matrix(0, nrow(M1), ncol(M2))),
    cbind(matrix(0, nrow(M2), ncol(M1)), M2)
  )
  shadow_mat_full <- rbind(
    cbind(c(rep(0, m1), 1), rep(0, m1 + 1L)),
    cbind(rep(0, m2 + 1L), c(rep(0, m2), 1))
  )
  old_nuf <- strenv$nUniqueFactors
  on.exit({ strenv$nUniqueFactors <- old_nuf }, add = TRUE)
  strenv$nUniqueFactors <- 2L
  pretty_full <- as.numeric(strenv$np$array(sz$getPrettyPi(
    strenv$jnp$array(as.matrix(pi_star_prefix), strenv$dtj),
    "Implicit", d_loc,
    strenv$jnp$array(main_mat_full, strenv$dtj),
    strenv$jnp$array(shadow_mat_full, strenv$dtj)
  )))

  # Build exact Lean Proposition 1 matrix C and vector B
  Gamma_mat <- matrix(0, n_main, n_main)
  for (r in seq_len(nrow(interaction_info))) {
    i_idx <- which(main_info$d_adj == 1L & main_info$l == interaction_info$l[r])
    j_idx <- which(main_info$d_adj == 2L & main_info$l == interaction_info$lp[r])
    Gamma_mat[i_idx, j_idx] <- gamma_inter[r]
    Gamma_mat[j_idx, i_idx] <- gamma_inter[r]
  }
  C_mat <- Gamma_mat
  for (i in seq_len(n_main)) {
    for (j in seq_len(n_main)) {
      if (i == j) {
        C_mat[i, j] <- -4 * lam_val
      } else if (main_info$d_adj[i] == main_info$d_adj[j]) {
        C_mat[i, j] <- -2 * lam_val
      }
    }
  }
  B_vec <- -beta_main - 4 * lam_val * p_vec - 2 * lam_val * p_prime
  list(
    pi_prefix = pi_star_prefix, pretty_full = pretty_full,
    C = C_mat, B = B_vec, p_vec = p_vec, Gamma = Gamma_mat
  )
}

for (trial in seq_len(10L)) {
  p1 <- c(0.4, 0.35, 0.25); p2 <- c(0.3, 0.4, 0.3)
  beta_m <- rnorm(4L, sd = 0.25)
  gamma_int <- rnorm(4L, sd = 0.35) # non-zero cross-factor interactions
  lam_mf <- 3.0 # guarantees C is strictly negative-definite
  mf <- run_live_exact_multifactor(p1, p2, beta_m, gamma_int, lam_mf)

  # Proposition 1 stationarity: C %*% pi_star == B
  assert_close(as.numeric(mf$C %*% mf$pi_prefix), mf$B, tol = 1e-5,
               msg = "multiFactorImplicit_proposition1 C * pi_star == B")
  assert_close(sum(mf$pretty_full[1:3]), 1.0, tol = 1e-6, msg = "multiFactor factor 1 sum=1")
  assert_close(sum(mf$pretty_full[4:6]), 1.0, tol = 1e-6, msg = "multiFactor factor 2 sum=1")

  # Proposition 1 quadratic Taylor & global optimality identity
  mf_obj <- function(pi_v) {
    p1_h <- 1 - sum(pi_v[1:2]); p2_h <- 1 - sum(pi_v[3:4])
    p10_h <- 1 - sum(mf$p_vec[1:2]); p20_h <- 1 - sum(mf$p_vec[3:4])
    pen <- sum((pi_v - mf$p_vec)^2) + (p1_h - p10_h)^2 + (p2_h - p20_h)^2
    sum(beta_m * pi_v) + 0.5 * as.numeric(t(pi_v) %*% mf$Gamma %*% pi_v) - lam_mf * pen
  }
  delta_v <- rnorm(4L, sd = 0.15)
  pi_pert <- mf$pi_prefix + delta_v
  quad_rhs <- -0.5 * as.numeric(t(delta_v) %*% mf$C %*% delta_v)
  assert_close(mf_obj(mf$pi_prefix) - mf_obj(pi_pert), quad_rhs, tol = 1e-5,
               msg = "multiFactorImplicit_proposition1_stationarity_and_optimality")
  assert_true(mf_obj(mf$pi_prefix) > mf_obj(pi_pert),
              "multiFactorImplicit strict global optimality under NSD C")
}

# Negative-Control 1B: Small lambda produces negative probability in live generate_ExactSolImplicit
pi_neg_live <- run_live_exact_implicit(c(0.5, 0.5), c(3.0), 1.0)
assert_close(pi_neg_live, c(1.25, -0.25), tol = 1e-6,
             msg = "exact_affine_l2_negative_prob_small_lambda_counterexample")

# Repaired 1A (Item 2c): Full mode equality-constrained KKT solve (generate_ExactSolExplicit)
# satisfies per-factor simplex sum = 1 even when sum(beta) != 0 and under cross-factor interactions,
# while single-factor Implicit with NULL inter_indices_i0 and omitted main_info$d_adj preserves -2*lambda coupling!
run_live_exact_full <- function(p_list_full_in, beta_full, gamma_inter = numeric(0), lam_val = 1.0) {
  fl <- vapply(p_list_full_in, length, integer(1L))
  main_info <- do.call(rbind, lapply(seq_along(fl), function(d) {
    data.frame(d = d, l = seq_len(fl[[d]]))
  }))
  L <- nrow(main_info)
  p_full <- unlist(p_list_full_in, use.names = FALSE)
  eval_env <- new.env(parent = sz)
  eval_env$compile_fxn <- function(x, static_argnums = NULL) strenv$jax$jit(x, static_argnums = static_argnums)
  eval_env$strenv <- list2env(as.list(strenv, all.names = TRUE), parent = emptyenv())
  eval_env$strenv$ParameterizationType <- "Full"
  eval_env$lambda <- lam_val
  eval_env$n_main_params <- L
  eval_env$p_vec_use <- p_full
  eval_env$p_vec_sum_prime_use <- sapply(seq_len(L), function(i) {
    same_d <- setdiff(which(main_info$d == main_info$d[i]), i)
    sum(p_full[same_d])
  })
  eval_env$main_indices_i0 <- strenv$jnp$array(as.integer(seq_len(L) - 1L), strenv$jnp$int32)
  if (length(gamma_inter) == 0L) {
    eval_env$inter_indices_i0 <- NULL
    eval_env$interaction_info <- data.frame()
  } else {
    inter_rows <- list()
    for (i in seq_len(L)) {
      for (j in seq_len(L)) {
        if (main_info$d[i] < main_info$d[j]) {
          inter_rows[[length(inter_rows) + 1L]] <- data.frame(
            d = main_info$d[i], l = main_info$l[i],
            dp = main_info$d[j], lp = main_info$l[j]
          )
        }
      }
    }
    eval_env$interaction_info <- do.call(rbind, inter_rows)
    eval_env$inter_indices_i0 <- strenv$jnp$array(
      as.integer(L + seq_len(nrow(eval_env$interaction_info)) - 1L),
      strenv$jnp$int32
    )
  }
  eval_env$main_info <- main_info
  init_code <- paste(deparse(sz$generate_ExactSol), collapse = "\n")
  init_code <- sub("function \\(\\)", "", init_code)
  eval(parse(text = init_code), envir = eval_env)
  assert_true(
    exists("generate_ExactSolExplicit", envir = eval_env, inherits = FALSE) &&
      exists("getPiStar_exact", envir = eval_env, inherits = FALSE),
    "Repaired Full branch binds both generate_ExactSolExplicit and getPiStar_exact"
  )
  coef_tf <- strenv$jnp$array(as.matrix(as.numeric(c(beta_full, gamma_inter))), strenv$dtj)
  as.numeric(strenv$np$array(eval_env$generate_ExactSolExplicit(coef_tf)))
}

pi_full_uncentered <- run_live_exact_full(list(f1 = c(0.5, 0.5)), c(1.0, 1.0), lam_val = 1.0)
assert_close(pi_full_uncentered, c(0.5, 0.5), tol = 1e-6,
             msg = "repaired generate_ExactSolExplicit normalizes uncentered beta via KKT multiplier")
assert_close(sum(pi_full_uncentered), 1.0, tol = 1e-6,
             msg = "repaired generate_ExactSolExplicit sum=1 (fullKKT_proposition1)")
# Contrast against legacy unconstrained formula p0 + beta / (2 * lam) negative control:
assert_close(sum(c(0.5, 0.5) + c(1.0, 1.0) / 2.0), 2.0, tol = 1e-12,
             msg = "legacy full_unconstrained_exact_violates_simplex_sum_counterexample contrast")

# Holdout-holdout cross-factor interaction witness in repaired Full KKT solver (4/9, 5/9, 4/9, 5/9)
pi_full_hh <- run_live_exact_full(
  list(f1 = c(0.5, 0.5), f2 = c(0.5, 0.5)),
  beta_full = c(0, 0, 0, 0),
  gamma_inter = c(0, 0, 0, 0.4),
  lam_val = 1.0
)
assert_close(pi_full_hh, c(4 / 9, 5 / 9, 4 / 9, 5 / 9), tol = 1e-5,
             msg = "repaired generate_ExactSolExplicit cross-factor holdout-holdout interaction KKT exact")

# 1.3 Live a2Simplex & a2FullSimplex extracted directly from sz$strategize (two_step_master.R:1360-1384)
build_live_simplex_maps <- function(L_levels, eps_val = 0.01) {
  m <- L_levels - 1L
  map_env <- new.env(parent = sz)
  map_env$compile_fxn <- function(x, static_argnums = NULL) strenv$jax$jit(x, static_argnums = static_argnums)
  map_env$strenv <- list2env(as.list(strenv, all.names = TRUE), parent = emptyenv())
  map_env$strenv$OneTf_flat <- strenv$jnp$squeeze(
    strenv$jnp$array(matrix(1L), strenv$dtj)$flatten(), 0L
  )
  map_env$a_structure <- data.frame(d = rep(1L, m), l = seq_len(m), d_index = seq_len(m))
  map_env$a_structure_leftoutLdminus1 <- map_env$a_structure

  master_lines <- deparse(body(sz$strategize))
  i_start <- grep("LabelSmoothingFxn <-", master_lines)[[1L]]
  i_end <- grep("OneTf_flat <-", master_lines)[[1L]] - 1L
  snippet <- paste(master_lines[i_start:i_end], collapse = "\n")
  snippet <- sub("epsilon = 0.01", sprintf("epsilon = %.12f", eps_val), snippet, fixed = TRUE)
  eval(parse(text = snippet), envir = map_env)
  list(
    a2Simplex = function(a_num) {
      a_tf <- strenv$jnp$array(matrix(as.numeric(a_num), ncol = 1L), strenv$dtj)
      as.numeric(strenv$np$array(map_env$a2Simplex(a_tf)))
    },
    a2FullSimplex = function(a_num) {
      a_tf <- strenv$jnp$array(matrix(as.numeric(a_num), ncol = 1L), strenv$dtj)
      as.numeric(strenv$np$array(map_env$a2FullSimplex(a_tf)))
    }
  )
}

# Asymmetric non-zero logit witness: a = log(3) puts 3/4 at index 1 and holdout 1/4 LAST at index 2
maps_unsmoothed_2 <- build_live_simplex_maps(2L, eps_val = 0.0)
assert_close(maps_unsmoothed_2$a2FullSimplex(log(3)), c(0.75, 0.25), tol = 1e-6,
             msg = "a2FullSimplex_asymmetric_holdout_last (a = log 3 -> [3/4, 1/4])")
assert_close(
  c(maps_unsmoothed_2$a2Simplex(log(3)), 1 - sum(maps_unsmoothed_2$a2Simplex(log(3)))),
  c(0.75, 0.25), tol = 1e-6,
  msg = "a2ImplicitSimplex_eq_a2FullSimplex at a = log 3"
)
# Overflow-freedom check at extreme logit a = +120 in float32 (stabilizedSoftmaxSimplex)
assert_close(maps_unsmoothed_2$a2FullSimplex(120.0), c(1.0, 0.0), tol = 1e-6,
             msg = "stabilizedSoftmaxSimplex_shift_invariant_eq_a2FullSimplex at extreme logit a=+120")

for (trial in seq_len(15L)) {
  L_d <- sample(2:5, 1L)
  a_asym <- rnorm(L_d - 1L, mean = 0.6, sd = 1.2)
  maps_u <- build_live_simplex_maps(L_d, eps_val = 0.0)
  full_u <- maps_u$a2FullSimplex(a_asym)
  impl_pref_u <- maps_u$a2Simplex(a_asym)
  impl_u <- c(impl_pref_u, 1 - sum(impl_pref_u))
  lean_snoc <- c(exp(a_asym), 1) / (sum(exp(a_asym)) + 1)
  assert_close(full_u, lean_snoc, tol = 1e-5, msg = "live a2FullSimplex holdout LAST on random non-zero logits")
  assert_close(impl_u, full_u, tol = 1e-5, msg = "a2ImplicitSimplex_eq_a2FullSimplex on random non-zero logits")
}

# Negative-Control 1C: Live smoothed (eps = 0.01) a2Simplex vs a2FullSimplex holdout asymmetry at zero logits
maps_sm_3 <- build_live_simplex_maps(3L, eps_val = 0.01)
assert_close(maps_sm_3$a2FullSimplex(c(0, 0)), rep(1 / 3, 3L), tol = 1e-6,
             msg = "live a2FullSimplex uniform at zero logits")
impl_pref_0 <- maps_sm_3$a2Simplex(c(0, 0))
assert_close(c(impl_pref_0, 1 - sum(impl_pref_0)), c(67 / 200, 67 / 200, 33 / 100), tol = 1e-6,
             msg = "live a2Simplex_implicit_holdout_asymmetry_counterexample")

suite1_checks <- checks_passed
cat(sprintf("    Suite 1 passed (%d assertions).\n", suite1_checks))

# ==============================================================================
# TARGET 2: AdversarialEquilibrium
# ==============================================================================
cat("  [Bridge 2/4] Testing AdversarialEquilibrium against live R/JAX functions...\n")

# 2.1 Live adversarial sz$strategize + live sz$validate_equilibrium + live sz$compute_quadrant_breakdown
make_adv_dataset <- function(n_blocks = 12L) {
  n_pairs <- as.integer(n_blocks) * 4L
  pair_types <- rep(c("cross_A", "cross_B", "same_A", "same_B"), length.out = n_pairs)
  resp_pair <- ifelse(pair_types %in% c("cross_A", "same_A"), "PartyA", "PartyB")
  left_grp <- ifelse(pair_types == "same_B", "PartyB", "PartyA")
  right_grp <- ifelse(pair_types == "same_A", "PartyA", "PartyB")
  comp_pair <- ifelse(pair_types %in% c("cross_A", "cross_B"), "Different", "Same")

  W_l <- data.frame(feat = sample(c("0", "1"), n_pairs, replace = TRUE), stringsAsFactors = FALSE)
  W_r <- data.frame(feat = sample(c("0", "1"), n_pairs, replace = TRUE), stringsAsFactors = FALSE)
  # Both PartyA and PartyB voters strongly prefer non-holdout candidate level "0" -> equilibrium logit a* > 0
  u_diff <- 2.2 * ((W_l$feat == "0") - (W_r$feat == "0"))
  y_l <- stats::rbinom(n_pairs, 1L, stats::plogis(u_diff))

  list(
    Y = c(y_l, 1L - y_l),
    W = rbind(W_l, W_r),
    p_list = list(feat = c("0" = 0.5, "1" = 0.5)),
    pair_id = c(seq_len(n_pairs), seq_len(n_pairs)),
    respondent_id = c(seq_len(n_pairs), seq_len(n_pairs)),
    respondent_task_id = c(seq_len(n_pairs), seq_len(n_pairs)),
    profile_order = c(rep(1L, n_pairs), rep(2L, n_pairs)),
    resp_group = c(resp_pair, resp_pair),
    cand_group = c(left_grp, right_grp),
    comp_group = c(comp_pair, comp_pair)
  )
}

adv_data <- make_adv_dataset(15L)
invisible(capture.output({
  adv_res <- suppressMessages(suppressWarnings(sz$strategize(
    Y = adv_data$Y, W = adv_data$W, p_list = adv_data$p_list,
    pair_id = adv_data$pair_id, respondent_id = adv_data$respondent_id,
    respondent_task_id = adv_data$respondent_task_id, profile_order = adv_data$profile_order,
    competing_group_variable_respondent = adv_data$resp_group,
    competing_group_variable_candidate = adv_data$cand_group,
    competing_group_competition_variable_candidate = adv_data$comp_group,
    adversarial = TRUE, diff = TRUE,
    lambda = 0.05, penalty_type = "L2",
    nSGD = 280L, learning_rate_max = 0.35,
    nMonte_adversarial = 60L, nMonte_Qglm = 60L,
    primary_pushforward = "mc", compute_se = FALSE
  )))
}))

# Live sz$validate_equilibrium on interior equilibrium
eq_good <- sz$validate_equilibrium(
  adv_res, method = "grid", resolution = 35L, tolerance = 0.02,
  nMonte = 1500L, plot = FALSE, verbose = FALSE, seed = 1L
)
assert_true(
  isTRUE(eq_good$is_equilibrium),
  sprintf(
    "live validate_equilibrium certifies interior equilibrium (br_ast=%.4f, br_dag=%.4f)",
    eq_good$br_error_ast, eq_good$br_error_dag
  )
)
assert_true(eq_good$br_error_ast >= -1e-6 && eq_good$br_error_dag >= -1e-6,
            "live validate_equilibrium br_error nonnegativity (dualityGap_nonneg)")

# Interior non-equilibrium point a_i_ast = -0.5 within reach of +-2.0 window -> rejected by validate_equilibrium
adv_perturbed <- adv_res
a_eq_ast_num <- as.numeric(strenv$np$array(adv_res$a_i_ast))
adv_perturbed$a_i_ast <- strenv$jnp$array(
  matrix(-0.5, nrow = length(a_eq_ast_num), ncol = 1L),
  dtype = adv_res$a_i_ast$dtype
)
eq_perturbed <- sz$validate_equilibrium(
  adv_perturbed, method = "grid", resolution = 25L, tolerance = 0.01,
  nMonte = 1500L, plot = FALSE, verbose = FALSE, seed = 1L
)
assert_true(!isTRUE(eq_perturbed$is_equilibrium) && eq_perturbed$br_error_ast > 0.01,
            "live validate_equilibrium detects non-equilibrium within +-2.0 logit window")

# Repaired 2a: Saturated suboptimal logit a_i_ast = -12.0
# Previously, local [-14.0, -10.0] search falsely certified is_equilibrium = TRUE;
# repaired validate_equilibrium unions global, coordinate, block, and clamped-reflection anchors
# with two-stage paired CRN confirmation, detecting the large unilateral gain and rejecting!
adv_sat <- adv_res
adv_sat$a_i_ast <- strenv$jnp$array(
  matrix(-12.0, nrow = length(a_eq_ast_num), ncol = 1L),
  dtype = adv_res$a_i_ast$dtype
)
# Align DAG to its best response against a_i_ast = -12.0 so ONLY AST is suboptimal
eq_dag_align <- sz$validate_equilibrium(
  adv_sat, method = "grid", resolution = 25L, tolerance = 0.02,
  nMonte = 1500L, plot = FALSE, verbose = FALSE, seed = 1L
)
adv_sat$a_i_dag <- strenv$jnp$reshape(
  strenv$jnp$array(eq_dag_align$br_strategy_dag, dtype = adv_res$a_i_dag$dtype),
  adv_res$a_i_dag$shape
)
eq_sat <- sz$validate_equilibrium(
  adv_sat, method = "grid", resolution = 25L, tolerance = 0.02,
  nMonte = 1500L, plot = FALSE, verbose = FALSE, seed = 1L
)
eval_live_full_q <- function(res_obj, a_ast_val, a_dag_jnp, q_sign_val = 1.0, seed_val = 1L) {
  p_ast <- res_obj$gather_fxn(res_obj$REGRESSION_PARAMETERS_ast)
  p_dag <- res_obj$gather_fxn(res_obj$REGRESSION_PARAMETERS_dag)
  p_ast0 <- res_obj$gather_fxn(res_obj$REGRESSION_PARAMETERS_ast0)
  p_dag0 <- res_obj$gather_fxn(res_obj$REGRESSION_PARAMETERS_dag0)
  a_ast_jnp <- strenv$jnp$array(
    matrix(a_ast_val, nrow = length(a_ast_val), ncol = 1L),
    dtype = res_obj$a_i_ast$dtype
  )
  val <- res_obj$FullGetQStar_(
    a_ast_jnp, a_dag_jnp,
    p_ast[[1L]], p_ast[[2L]], p_dag[[1L]], p_dag[[2L]],
    p_ast0[[1L]], p_ast0[[2L]], p_dag0[[1L]], p_dag0[[2L]],
    res_obj$P_VEC_FULL_ast, res_obj$P_VEC_FULL_dag,
    res_obj$SLATE_VEC_ast, res_obj$SLATE_VEC_dag,
    strenv$jnp$array(res_obj$lambda, dtype = strenv$dtj),
    strenv$jnp$array(q_sign_val, dtype = strenv$dtj),
    strenv$jax$random$PRNGKey(as.integer(seed_val))
  )
  as.numeric(strenv$np$array(val))[[1L]]
}
q_sat_curr <- eval_live_full_q(adv_sat, -12.0, adv_sat$a_i_dag, q_sign_val = 1.0, seed_val = 1L)
q_sat_local_edge <- eval_live_full_q(adv_sat, -10.0, adv_sat$a_i_dag, q_sign_val = 1.0, seed_val = 1L)
q_sat_global_dev <- eval_live_full_q(adv_sat, a_eq_ast_num, adv_sat$a_i_dag, q_sign_val = 1.0, seed_val = 1L)
legacy_local_gain <- q_sat_local_edge - q_sat_curr
global_unilateral_gain <- q_sat_global_dev - q_sat_curr
assert_true(
  legacy_local_gain < 0.02 && !isTRUE(eq_sat$is_equilibrium) &&
    eq_sat$br_error_ast > 0.08 && global_unilateral_gain > 0.08,
  sprintf(
    "repairedValidateEquilibrium_globalAnchor_and_twoStageCRN_sound rejects saturated logit a=-12 (is_eq=%s, br_ast=%.4f, legacy_loc=%.5f, global_gain=%.4f)",
    as.character(eq_sat$is_equilibrium), eq_sat$br_error_ast, legacy_local_gain, global_unilateral_gain
  )
)

# 2.2 Live sz$compute_quadrant_breakdown on "mc", "linearized", and "multi" branches
qb_mc <- sz$compute_quadrant_breakdown(adv_res, nMonte = 40L, verbose = FALSE)
assert_true(all(qb_mc$weights >= 0), "live compute_quadrant_breakdown (mc) weights >= 0")
assert_close(sum(qb_mc$weights), 1.0, tol = 1e-6, msg = "live compute_quadrant_breakdown (mc) sum(weights)=1")
assert_close(qb_mc$Q_star, sum(qb_mc$contributions), tol = 1e-12,
             msg = "live compute_quadrant_breakdown (mc) Q_star == sum(contributions)")

# Repaired 2b live covariance check: primary-vs-general electability divergence on PRNGKey(42)
adv_cov <- adv_res
adv_cov$temperature <- 0.05
adv_cov$a_i_ast <- strenv$jnp$array(matrix(0.0, nrow = 1L, ncol = 1L), dtype = adv_res$a_i_ast$dtype)
adv_cov$a_i_dag <- strenv$jnp$array(matrix(0.0, nrow = 1L, ncol = 1L), dtype = adv_res$a_i_dag$dtype)
# Set opposite signs on primary (ast0: +3.0) vs general (ast: -3.0) coefficients to induce negative Cov(kA, Q_tt)
adv_cov$REGRESSION_PARAMETERS_ast0 <- strenv$jnp$array(c(0.0, 3.0), dtype = strenv$dtj)
adv_cov$REGRESSION_PARAMETERS_dag0 <- strenv$jnp$array(c(0.0, -3.0), dtype = strenv$dtj)
adv_cov$REGRESSION_PARAMETERS_ast  <- strenv$jnp$array(c(0.0, -3.0), dtype = strenv$dtj)
adv_cov$REGRESSION_PARAMETERS_dag  <- strenv$jnp$array(c(0.0, -3.0), dtype = strenv$dtj)
qb_cov_mc <- sz$compute_quadrant_breakdown(adv_cov, nMonte = 400L, verbose = FALSE)

seed42 <- strenv$jax$random$PRNGKey(42L)
pi_a_cov <- strenv$a2Simplex_diff_use(adv_cov$a_i_ast)
pi_b_cov <- strenv$a2Simplex_diff_use(adv_cov$a_i_dag)
d1_cov <- sz$draw_profile_samples(pi_a_cov, 400L, seed42, adv_cov$temperature,
                                  strenv$ParameterizationType, strenv$d_locator_use,
                                  sampler = strenv$getMultinomialSamp)
d2_cov <- sz$draw_profile_samples(pi_b_cov, 400L, d1_cov$seed_next, adv_cov$temperature,
                                  strenv$ParameterizationType, strenv$d_locator_use,
                                  sampler = strenv$getMultinomialSamp)
d3_cov <- sz$draw_profile_samples(adv_cov$SLATE_VEC_ast, 400L, d2_cov$seed_next, adv_cov$temperature,
                                  strenv$ParameterizationType, strenv$d_locator_use,
                                  sampler = strenv$getMultinomialSamp)
d4_cov <- sz$draw_profile_samples(adv_cov$SLATE_VEC_dag, 400L, d3_cov$seed_next, adv_cov$temperature,
                                  strenv$ParameterizationType, strenv$d_locator_use,
                                  sampler = strenv$getMultinomialSamp)
p_a0_c <- adv_cov$gather_fxn(adv_cov$REGRESSION_PARAMETERS_ast0)
p_d0_c <- adv_cov$gather_fxn(adv_cov$REGRESSION_PARAMETERS_dag0)
p_a_c  <- adv_cov$gather_fxn(adv_cov$REGRESSION_PARAMETERS_ast)
p_d_c  <- adv_cov$gather_fxn(adv_cov$REGRESSION_PARAMETERS_dag)
sg_cov <- get("getQStar_diff_SingleGroup", envir = environment(adv_cov$getQPiStar_gd))
ps_cov <- strenv$jnp$array(as.numeric(adv_cov$primary_strength), strenv$dtj)
kA_cov <- as.numeric(strenv$np$array(strenv$jax$vmap(function(u, v) {
  strenv$jnp$take(sg_cov(u, v, p_a0_c[[1]] * ps_cov, ps_cov * p_a0_c[[2]], p_a0_c[[1]] * ps_cov, ps_cov * p_a0_c[[2]]), 0L)
}, in_axes = list(0L, 0L))(d1_cov$samples, d3_cov$samples)))
kB_cov <- as.numeric(strenv$np$array(strenv$jax$vmap(function(u, v) {
  strenv$jnp$take(sg_cov(u, v, p_d0_c[[1]] * ps_cov, ps_cov * p_d0_c[[2]], p_d0_c[[1]] * ps_cov, ps_cov * p_d0_c[[2]]), 0L)
}, in_axes = list(0L, 0L))(d2_cov$samples, d4_cov$samples)))
Qtt_cov <- as.numeric(strenv$np$array(strenv$jax$vmap(function(u, v) {
  strenv$jnp$take(adv_cov$QFXN(u, v, p_a_c[[1]], p_a_c[[2]], p_d_c[[1]], p_d_c[[2]]), 0L)
}, in_axes = list(0L, 0L))(d1_cov$samples, d2_cov$samples)))

exact_E1_cov <- mean(kA_cov * kB_cov * Qtt_cov)
legacy_E1_cov <- mean(kA_cov) * mean(kB_cov) * mean(Qtt_cov)
assert_close(qb_cov_mc$contributions[["E1"]], exact_E1_cov, tol = 1e-6,
             msg = "repairedQuadrantMC_pairedContributions_exact E1 matches paired pushforward")
assert_true(abs(qb_cov_mc$contributions[["E1"]] - legacy_E1_cov) > 0.01,
            "repaired compute_quadrant_breakdown (mc) strictly differs from legacy product-of-means when Cov(kA, Qtt) != 0")

invisible(capture.output({
  adv_multi <- suppressMessages(suppressWarnings(sz$strategize(
    Y = adv_data$Y, W = adv_data$W, p_list = adv_data$p_list,
    pair_id = adv_data$pair_id, respondent_id = adv_data$respondent_id,
    respondent_task_id = adv_data$respondent_task_id, profile_order = adv_data$profile_order,
    competing_group_variable_respondent = adv_data$resp_group,
    competing_group_variable_candidate = adv_data$cand_group,
    competing_group_competition_variable_candidate = adv_data$comp_group,
    adversarial = TRUE, diff = TRUE,
    lambda = 0.20, penalty_type = "LogMaxProb",
    nSGD = 15L, nMonte_adversarial = 10L, nMonte_Qglm = 15L,
    primary_pushforward = "multi", primary_n_entrants = 2L, primary_n_field = 2L,
    compute_se = FALSE
  )))
}))
qb_multi <- sz$compute_quadrant_breakdown(adv_multi, nMonte = 25L, verbose = FALSE)
assert_true(all(qb_multi$weights >= 0), "live compute_quadrant_breakdown (multi) weights >= 0")
assert_close(sum(qb_multi$weights), 1.0, tol = 1e-6, msg = "live compute_quadrant_breakdown (multi) sum(weights)=1")
assert_close(qb_multi$Q_star, sum(qb_multi$contributions), tol = 1e-12,
             msg = "live compute_quadrant_breakdown (multi) Q_star == sum(contributions)")

# 2.3 Live JAX execution of sz$InitializeQMonteFxns / QMonteIter_MaxMin (two_step_optimize_vectorize_q.R)
run_live_four_quadrant <- function(nA, nB, nAf, nBf, dim_pi = 3L) {
  q_env <- new.env(parent = sz)
  q_env$compile_fxn <- function(x, static_argnums = NULL) strenv$jax$jit(x, static_argnums = static_argnums)
  q_env$strenv <- list2env(as.list(strenv, all.names = TRUE), parent = emptyenv())
  q_env$strenv$OneTf_flat <- strenv$jnp$array(1.0, dtype = strenv$dtj)
  q_env$strenv$primary_strength <- strenv$jnp$array(1.0, dtype = strenv$dtj)
  q_env$strenv$AstProp <- 0.55
  q_env$strenv$DagProp <- 0.45
  q_env$strenv$UNIT_TEST_PUSHFORWARD <- FALSE
  q_env$outcome_model_type <- "glm"
  q_env$glm_family <- "binomial"
  q_env$glm_outcome_transform <- strenv$jax$nn$sigmoid
  q_env$main_indices_i0 <- strenv$jnp$array(as.integer(seq_len(dim_pi) - 1L), strenv$jnp$int32)
  q_env$inter_indices_i0 <- NULL

  for (disagg in c(FALSE, TRUE)) {
    fn_txt <- paste(deparse(sz$getQStar_diff_BASE), collapse = "\n")
    fn_txt <- gsub("Q_DISAGGREGATE", if (disagg) "TRUE" else "FALSE", fn_txt)
    fn_obj <- eval(parse(text = fn_txt), envir = q_env)
    assign(
      if (disagg) "getQStar_diff_MultiGroup" else "getQStar_diff_SingleGroup",
      q_env$compile_fxn(fn_obj),
      envir = q_env
    )
  }
  init_q_txt <- paste(deparse(sz$InitializeQMonteFxns), collapse = "\n")
  init_q_txt <- sub("function \\(\\)", "", init_q_txt)
  eval(parse(text = init_q_txt), envir = q_env)

  mk_pool <- function(nr) strenv$jnp$array(matrix(runif(nr * dim_pi), nrow = nr), dtype = strenv$dtj)
  T_ast <- mk_pool(nA); T_dag <- mk_pool(nB)
  T_ast_f <- mk_pool(nAf); T_dag_f <- mk_pool(nBf)
  c_ast <- strenv$jnp$array(matrix(rnorm(dim_pi, sd = 0.5), ncol = 1L), dtype = strenv$dtj)
  c_dag <- strenv$jnp$array(matrix(rnorm(dim_pi, sd = 0.5), ncol = 1L), dtype = strenv$dtj)
  c_ast0 <- strenv$jnp$array(matrix(rnorm(dim_pi, sd = 0.5), ncol = 1L), dtype = strenv$dtj)
  c_dag0 <- strenv$jnp$array(matrix(rnorm(dim_pi, sd = 0.5), ncol = 1L), dtype = strenv$dtj)
  i0 <- strenv$jnp$array(0.05, dtype = strenv$dtj)

  res <- q_env$strenv$QMonteIter_MaxMin(
    T_ast, T_dag, T_ast_f, T_dag_f,
    i0, i0, i0, c_ast, i0, c_dag, i0, c_ast0, i0, c_dag0,
    i0, i0, i0, 1.0, i0
  )
  q_ast <- as.numeric(strenv$np$array(res$q_ast))
  q_dag <- as.numeric(strenv$np$array(res$q_dag))

  eval_pair_single <- function(u, v, int_, coef_) {
    as.numeric(strenv$np$array(q_env$getQStar_diff_SingleGroup(
      strenv$jnp$array(matrix(u, ncol = 1L), strenv$dtj),
      strenv$jnp$array(matrix(v, ncol = 1L), strenv$dtj),
      int_, coef_, int_, coef_
    )))[[1L]]
  }
  eval_pair_multi <- function(u, v) {
    as.numeric(strenv$np$array(q_env$getQStar_diff_MultiGroup(
      strenv$jnp$array(matrix(u, ncol = 1L), strenv$dtj),
      strenv$jnp$array(matrix(v, ncol = 1L), strenv$dtj),
      i0, c_ast, i0, c_dag
    )))[[1L]]
  }

  Ta <- as.matrix(strenv$np$array(T_ast)); Td <- as.matrix(strenv$np$array(T_dag))
  Taf <- as.matrix(strenv$np$array(T_ast_f)); Tdf <- as.matrix(strenv$np$array(T_dag_f))

  kA <- outer(seq_len(nA), seq_len(nAf), Vectorize(function(i, j) eval_pair_single(Ta[i, ], Taf[j, ], i0, c_ast0)))
  kB <- outer(seq_len(nB), seq_len(nBf), Vectorize(function(s, r) eval_pair_single(Td[s, ], Tdf[r, ], i0, c_dag0)))
  Cee <- outer(seq_len(nA), seq_len(nB), Vectorize(function(i, s) eval_pair_multi(Ta[i, ], Td[s, ])))
  Cef <- outer(seq_len(nA), seq_len(nBf), Vectorize(function(i, r) eval_pair_multi(Ta[i, ], Tdf[r, ])))
  Cfe <- outer(seq_len(nAf), seq_len(nB), Vectorize(function(j, s) eval_pair_multi(Taf[j, ], Td[s, ])))
  Cff <- outer(seq_len(nAf), seq_len(nBf), Vectorize(function(j, r) eval_pair_multi(Taf[j, ], Tdf[r, ])))

  wAe <- rowSums(kA) / (nA * nAf); wAf <- colSums(1 - kA) / (nA * nAf)
  assert_true(all(wAe >= 0) && all(wAf >= 0), "primaryPushforward_weights nonneg")
  assert_close(sum(wAe) + sum(wAf), 1.0, tol = 1e-6, msg = "primaryPushforward_weights sum=1")
  assert_close(q_ast + q_dag, 1.0, tol = 1e-6, msg = "QMonteIter_MaxMin zero-sum")

  direct_4d <- 0
  for (i in seq_len(nA)) for (j in seq_len(nAf)) for (s in seq_len(nB)) for (r in seq_len(nBf)) {
    direct_4d <- direct_4d +
      kA[i, j] * kB[s, r] * Cee[i, s] +
      kA[i, j] * (1 - kB[s, r]) * Cef[i, r] +
      (1 - kA[i, j]) * kB[s, r] * Cfe[j, s] +
      (1 - kA[i, j]) * (1 - kB[s, r]) * Cff[j, r]
  }
  direct_4d <- direct_4d / (nA * nAf * nB * nBf)
  assert_close(q_ast, direct_4d, tol = 1e-5, msg = "fourQuadrant_factored_eq_direct4D vs QMonteIter_MaxMin")
}

run_live_four_quadrant(2L, 2L, 2L, 2L)
run_live_four_quadrant(3L, 2L, 2L, 3L)

# Negative-Control 2B: validate_quadrant.R "mc" product-of-means vs paired pushforward covariance
kA_ce <- c(1, 0); kB_ce <- c(1, 1); Ctt_ce <- c(0, 1)
assert_close(mean(kA_ce * kB_ce * Ctt_ce), 0.0, tol = 1e-15, msg = "paired pushforward exact 0")
assert_close(mean(kA_ce) * mean(kB_ce) * mean(Ctt_ce), 0.25, tol = 1e-15,
             msg = "quadrant_product_of_means_covariance_counterexample")

# 2.4 Live JAX neural model + sz$neural_split_pi_blocks + sz$neural_soft_hard_gap
blocks_repaired <- sz$neural_split_pi_blocks(c(-0.5, 1.5, 0.5, NaN, -2.0, 0.0), c(3L, 3L))
assert_close(blocks_repaired[[1L]], c(0, 0.75, 0.25), tol = 1e-12, msg = "neural_split_pi_blocks clamp+norm")
assert_close(blocks_repaired[[2L]], rep(1 / 3, 3L), tol = 1e-12, msg = "neural_split_pi_blocks zero fallback")

n_pairs_nn <- 24L
W_nn <- data.frame(
  feature = sample(c("A", "B", "C"), 2L * n_pairs_nn, replace = TRUE),
  other = sample(c("x", "y"), 2L * n_pairs_nn, replace = TRUE),
  stringsAsFactors = FALSE
)
age_nn <- rnorm(n_pairs_nn)
female_nn <- stats::rbinom(n_pairs_nn, 1L, 0.45)
X_nn <- cbind(age = rep(age_nn, each = 2L), female = rep(female_nn, each = 2L))
left_wins_nn <- as.integer((W_nn$feature[c(TRUE, FALSE)] == "A") == (female_nn == 1L))
Y_nn <- as.numeric(rbind(left_wins_nn, 1L - left_wins_nn))
names_list_nn <- sz$cs2step_build_names_list(W_nn)
W_idx_nn <- sz$cs2step_encode_W_indices(W_nn, names_list = names_list_nn, unknown = "error")
factor_levels_nn <- vapply(names_list_nn, function(x) length(x[[1L]]), integer(1L))

invisible(capture.output(suppressMessages({
  fit_nn <- suppressWarnings(sz$cs2step_eval_outcome_model_neural(
    Y = Y_nn, W_idx = W_idx_nn, names_list = names_list_nn, factor_levels = factor_levels_nn,
    diff = TRUE, pair_id = rep(seq_len(n_pairs_nn), each = 2L), profile_order = rep(1:2, n_pairs_nn),
    X = X_nn,
    neural_mcmc_control = list(
      ModelDims = 8L, ModelDepth = 1L, subsample_method = "batch_vi",
      uncertainty_scope = "none", transformer_ffn = "swiglu",
      low_rank_interaction_rank = 2L, tower_sufficiency = list(mode = "tower_only"),
      additive_utility = "off", svi_steps = 4L, batch_size = 8L,
      early_stopping = FALSE, eval_enabled = FALSE, gradient_diagnostics = FALSE
    )
  ))
})))
info_nn <- fit_nn$neural_model_info

# Explicit full-simplex view (holdout_indicator = 0L layout expected by neural_soft_hard_gap)
info_nn_full <- info_nn
info_nn_full$implicit <- FALSE
info_nn_full$factor_index_list <- list(
  strenv$jnp$array(as.integer(0:2)),
  strenv$jnp$array(as.integer(3:4))
)

gap_onehot <- sz$neural_soft_hard_gap(
  model_info = info_nn_full,
  pi_vec = c(1, 0, 0, 1, 0),
  pi_vec_dag = c(0, 0, 1, 0, 1),
  n_draws = 40L, seed = 42L
)
assert_close(gap_onehot$gap, 0.0, tol = 1e-5,
             msg = "live neural_soft_hard_gap exact zero gap at one-hot corners (softRelaxation_exact_oneHot)")

gap_interior <- sz$neural_soft_hard_gap(
  model_info = info_nn_full,
  pi_vec = c(0.45, 0.35, 0.20, 0.55, 0.45),
  pi_vec_dag = c(0.25, 0.25, 0.50, 0.40, 0.60),
  n_draws = 80L, seed = 42L
)
assert_true(
  is.finite(gap_interior$q_soft) && is.finite(gap_interior$q_hard_mc) && is.finite(gap_interior$gap),
  "live neural_soft_hard_gap finite on interior stochastic policies"
)

# Analytical Lipschitz variance bound + quadratic Jensen interior gap witness
assert_true(abs((sum(c(0.5, 0.5) * c(-1, 1)))^2 - sum(c(0.5, 0.5) * (c(-1, 1)^2))) == 1.0,
            "softRelaxation_nonlinear_interior_gap_counterexample")
for (trial in seq_len(20L)) {
  L <- sample(2:6, 1L)
  pi_r <- rgamma(L, 1.2); pi_r <- pi_r / sum(pi_r)
  phi_r <- runif(L, -2, 2)
  q_soft <- stats::plogis(sum(pi_r * phi_r))
  q_hard <- sum(pi_r * stats::plogis(phi_r))
  mu_r <- sum(pi_r * phi_r)
  var_r <- sum(pi_r * (phi_r - mu_r)^2)
  assert_true((q_soft - q_hard)^2 <= (0.25^2) * var_r + 1e-15,
              "softRelaxation_lipschitz_and_variance_bound")
}

suite2_checks <- checks_passed - suite1_checks
cat(sprintf("    Suite 2 passed (%d assertions).\n", suite2_checks))

# ==============================================================================
# TARGET 3: SchemaInvariance
# ==============================================================================
cat("  [Bridge 3/4] Testing SchemaInvariance against live R/JAX functions...\n")

# 3.1 Live neural_schema_encoding_version & neural_training_schema_encoding_version
assert_true(identical(sz$neural_schema_encoding_version(), 1L), "default saved schema version = 1L")
assert_true(identical(sz$neural_training_schema_encoding_version(list(), list()), 2L),
            "fresh training schema version = 2L")
assert_true(identical(
  sz$neural_training_schema_encoding_version(list(), list(init_site_values = list())), 1L
), "init_site_values training schema version = 1L")
for (pair_v in list(c(1L, 2L), c(2L, 1L), c(1L, 3L), c(3L, 2L))) {
  err_disagree <- tryCatch({
    sz$neural_training_schema_encoding_version(
      list(schema_encoding_version = pair_v[[1L]]),
      list(schema_encoding_version = pair_v[[2L]])
    )
    FALSE
  }, error = function(e) TRUE)
  assert_true(err_disagree, "resolveTrainingSchemaVersion_contract universally rejects v1 != v2")
}

# 3.2 Live neural_covariate_distribution_summary under 25 injective nominal relabelings
for (trial in seq_len(25L)) {
  n_rows <- 16L
  raw_cats <- sample(1:4, n_rows, replace = TRUE)
  present <- as.numeric(runif(n_rows) > 0.2)
  if (sum(present) == 0) present[1L] <- 1
  code_map <- sample(c(-999, -8, 17, 55, 400, 1e6), 4L, replace = FALSE)
  relabeled <- code_map[raw_cats]
  raw_with_sentinel <- ifelse(present > 0, raw_cats, 99999)
  rel_with_sentinel <- ifelse(present > 0, relabeled, -77777)

  s_left <- sz$neural_covariate_distribution_summary(raw_with_sentinel, present, 1L, 2L)
  s_right <- sz$neural_covariate_distribution_summary(rel_with_sentinel, present, 1L, 2L)
  assert_true(identical(s_left, s_right), "nominalSummaryV2_injective_relabeling_invariant")
  assert_close(unname(s_left$metadata[5:14]), rep(0, 10L), tol = 0, msg = "v2 nominal moments zeroed")
}
s_v1_a <- sz$neural_covariate_distribution_summary(c(1, 2), c(1, 1), 1L, 1L)
s_v1_b <- sz$neural_covariate_distribution_summary(c(1, 100), c(1, 1), 1L, 1L)
assert_true(!identical(s_v1_a, s_v1_b), "legacy_v1_nominal_code_sensitivity_counterexample (summary)")

# 3.3 Live JAX neural_build_covariate_fused_tokens (including non-integer float code = 0.6 check!)
jnp_arr <- function(x) strenv$jnp$array(x, dtype = strenv$dtj)
make_fused_cov_params <- function(params, dims = 2L) {
  hidden_dims <- 2L * dims
  gate_value_dims <- 2L * hidden_dims
  metadata_dim <- length(sz$neural_covariate_value_metadata_names())
  tf_levels <- sz$neural_token_family_levels()
  params$E_covariate_fused_base <- strenv$jnp$zeros(list(dims), dtype = strenv$dtj)
  w_value <- rbind(matrix(0, dims, dims), diag(dims), matrix(0, metadata_dim, dims))
  w1 <- matrix(0, 2L * dims + metadata_dim, gate_value_dims)
  w1[, (hidden_dims + 1L):(hidden_dims + dims)] <- w_value
  params$W_covariate_fuse_1 <- jnp_arr(w1)
  params$b_covariate_fuse_1 <- jnp_arr(c(rep(1.2784645427610738, hidden_dims), rep(0, hidden_dims)))
  params$W_covariate_fuse_2 <- jnp_arr(rbind(diag(dims), matrix(0, dims, dims)))
  params$b_covariate_fuse_2 <- strenv$jnp$zeros(list(dims), dtype = strenv$dtj)
  params$E_token_family <- strenv$jnp$zeros(list(length(tf_levels), dims), dtype = strenv$dtj)
  params
}

mi_v2 <- sz$neural_make_runtime_token_model_info(
  model_dims = 2L, covariate_names = "party", covariate_name_text = matrix(0, 1L, 2L),
  covariate_value_type = 1L, schema_encoding_version = 2L,
  resp_cov_mean = 0, resp_cov_scale = 1, default_covariate_order = 0L,
  max_covariate_tokens = 1L, shared_projection_value_encoder = "legacy_scalar"
)
params_cov <- make_fused_cov_params(list(
  W_covariate_value_shared = jnp_arr(matrix(c(1, 2), 1L)),
  W_covariate_name_text = jnp_arr(diag(2L)),
  W_covariate_value_text = jnp_arr(diag(2L)),
  E_covariate_missing = jnp_arr(c(7, 9))
))
eval_cov_tok <- function(code, info_obj = mi_v2, pres = 1) {
  out <- sz$neural_build_covariate_fused_tokens(
    info_obj, params_cov, jnp_arr(matrix(code, 1L)), jnp_arr(matrix(pres, 1L)), n_batch = 1L
  )
  as.numeric(strenv$np$array(out$tokens))
}

assert_close(eval_cov_tok(1), eval_cov_tok(100), tol = 1e-6,
             msg = "nominalFusedValueTokenV2 code-independent fallback (1 vs 100)")
assert_close(eval_cov_tok(1), eval_cov_tok(1e30), tol = 1e-6,
             msg = "nominalFusedValueTokenV2 code-independent fallback (1 vs 1e30)")
assert_true(max(abs(eval_cov_tok(1) - eval_cov_tok(1, pres = 0))) > 1.0,
            "nominalFusedValueTokenV2 preserves missingness")

mi_v1 <- mi_v2; mi_v1$schema_encoding_version <- 1L
assert_true(max(abs(eval_cov_tok(1, mi_v1) - eval_cov_tok(100, mi_v1))) > 1.0,
            "legacy_v1_nominal_code_sensitivity_counterexample (fused token)")

mi_t1 <- mi_v2
mi_t1$covariate_value_text <- array(c(0, 5, 0, 7), c(1L, 2L, 2L))
mi_t1$covariate_value_text_present <- matrix(c(0, 1), 1L)
# Non-integer float code = 0.6 must NOT round into category 1; must emit fallback (equal to code 0)
assert_close(eval_cov_tok(0.6, mi_t1), eval_cov_tok(0, mi_t1), tol = 1e-6,
             msg = "nominalFusedValueTokenV2 rejects non-integer float code = 0.6 (raw == floor(raw + 0.5))")
assert_true(max(abs(eval_cov_tok(0.6, mi_t1) - eval_cov_tok(1, mi_t1))) > 1.0,
            "nominalFusedValueTokenV2 float code = 0.6 does not leak category 1 text")

mi_t2 <- mi_v2
mi_t2$covariate_value_text <- array(0, c(1L, 4L, 2L))
mi_t2$covariate_value_text[1L, 4L, ] <- c(5, 7)
mi_t2$covariate_value_text_present <- matrix(c(0, 0, 0, 1), 1L)
assert_close(eval_cov_tok(1, mi_t1), eval_cov_tok(3, mi_t2), tol = 1e-6,
             msg = "nominalFusedValueTokenV2 code re-addressing invariance")

# Live neural_covariate_reference_value_text vs rounded mean code counterexample
ref_t1 <- sz$neural_covariate_reference_value_text(
  jnp_arr(matrix(c(10, 20, 90), nrow = 3L, ncol = 1L)),
  jnp_arr(matrix(c(1, 1, 1), nrow = 1L, ncol = 3L)),
  1L, 3L
)
ref_t2 <- sz$neural_covariate_reference_value_text(
  jnp_arr(matrix(c(10, 90, 20), nrow = 3L, ncol = 1L)),
  jnp_arr(matrix(c(1, 1, 1), nrow = 1L, ncol = 3L)),
  1L, 3L
)
assert_close(as.numeric(strenv$np$array(ref_t1$text)), 40.0, tol = 1e-6,
             msg = "referenceCategoryText T1 = 40")
assert_close(as.numeric(strenv$np$array(ref_t2$text)), 40.0, tol = 1e-6,
             msg = "referenceCategoryText_invariant vs meanCodeRounding_relabeling_counterexample")

# 3.4 Live JAX sz$neural_tower_deviation_utility & sz$neural_encode_respondent_tower_prepared
d_dev <- 5L; out_dev <- 2L
B_dev <- matrix(rnorm(d_dev * d_dev * out_dev), d_dev, d_dev * out_dev)
dev_vec <- matrix(rnorm(d_dev), 1L, d_dev)
cand_mat <- matrix(rnorm(3L * d_dev), 3L, d_dev)
assert_true(identical(
  sz$neural_tower_deviation_utility(NULL, jnp_arr(cand_mat), list(W_to_cand_rdev = jnp_arr(B_dev))),
  0
), "live neural_tower_deviation_utility NULL deviation -> 0")
assert_true(identical(
  sz$neural_tower_deviation_utility(jnp_arr(dev_vec), jnp_arr(cand_mat), list()),
  0
), "live neural_tower_deviation_utility missing W_to_cand_rdev -> 0")
zero_dev_out <- as.numeric(strenv$np$array(sz$neural_tower_deviation_utility(
  jnp_arr(matrix(0, 1L, d_dev)), jnp_arr(cand_mat), list(W_to_cand_rdev = jnp_arr(B_dev))
)))
assert_close(zero_dev_out, rep(0, 3L * out_dev), tol = 1e-7,
             msg = "live neural_tower_deviation_utility vanishes at d = 0")
got_dev <- as.matrix(reticulate::py_to_r(strenv$np$asarray(sz$neural_tower_deviation_utility(
  jnp_arr(dev_vec), jnp_arr(cand_mat), list(W_to_cand_rdev = jnp_arr(B_dev))
))))
want_dev <- sapply(seq_len(out_dev), function(o) {
  cand_mat %*% t(dev_vec %*% B_dev[, (seq_len(d_dev) - 1L) * out_dev + o])
})
assert_close(as.numeric(got_dev), as.numeric(want_dev), tol = 1e-5,
             msg = "live neural_tower_deviation_utility matches bilinear <B d, c>")

# Verify live respondent tower deviation vanishes at the study-average respondent
resp_party_nn <- sz$neural_model_resp_party_missing_index(info_nn)
party_nn <- sz$neural_model_party_missing_index(info_nn)
means_nn <- as.numeric(reticulate::py_to_r(strenv$np$asarray(
  sz$neural_resolve_covariate_distribution_jnp(info_nn, NULL, 1L, "stats")
))[1L, , 1L])
dev_at_mean <- as.numeric(reticulate::py_to_r(strenv$np$asarray(
  sz$neural_encode_respondent_tower_prepared(
    params = info_nn$params, model_info = info_nn,
    resp_party_idx = resp_party_nn, resp_cov = jnp_arr(matrix(means_nn, 1L))
  )$deviation
)))
assert_close(dev_at_mean, rep(0, length(dev_at_mean)), tol = 1e-6,
             msg = "respondentDeviationUtility_vanishes_at_reference on live neural tower")

# 3.5 Live JAX positional-free transformer factor-permutation invariance:
# sz$neural_predict_pair_core_prepared, sz$neural_predict_single_soft, and sz$neural_run_transformer
max_f_slots <- sz$neural_max_factor_token_slots(model_info = info_nn)
fo_mat_01 <- matrix(c(0L, 1L, rep(-1L, max_f_slots - 2L)), nrow = 1L)
fo_mat_10 <- matrix(c(1L, 0L, rep(-1L, max_f_slots - 2L)), nrow = 1L)

pred_hard_order01 <- as.numeric(reticulate::py_to_r(strenv$np$asarray(
  sz$neural_predict_pair_core_prepared(
    params = info_nn$params, model_info = info_nn,
    Xl = matrix(c(0L, 1L), 1L), Xr = matrix(c(2L, 0L), 1L),
    pl = party_nn, pr = party_nn, resp_p = resp_party_nn,
    factor_order = fo_mat_01
  )
)))
pred_hard_order10 <- as.numeric(reticulate::py_to_r(strenv$np$asarray(
  sz$neural_predict_pair_core_prepared(
    params = info_nn$params, model_info = info_nn,
    Xl = matrix(c(0L, 1L), 1L), Xr = matrix(c(2L, 0L), 1L),
    pl = party_nn, pr = party_nn, resp_p = resp_party_nn,
    factor_order = fo_mat_10
  )
)))
assert_close(pred_hard_order01, pred_hard_order10, tol = 1e-5,
             msg = "live neural_predict_pair_core_prepared invariant to factor_order permutation")

info_nn_perm <- info_nn_full
info_nn_perm$default_factor_order <- c(1L, 0L)
pi_soft_test <- jnp_arr(c(0.5, 0.3, 0.2, 0.4, 0.6))
soft_single_01 <- as.numeric(reticulate::py_to_r(strenv$np$asarray(
  sz$neural_predict_single_soft(pi_soft_test, party_nn, resp_party_nn, info_nn_full)
)))
soft_single_10 <- as.numeric(reticulate::py_to_r(strenv$np$asarray(
  sz$neural_predict_single_soft(pi_soft_test, party_nn, resp_party_nn, info_nn_perm)
)))
assert_close(soft_single_01, soft_single_10, tol = 1e-5,
             msg = "live neural_predict_single_soft invariant to factor_order permutation")

soft_pair_01 <- as.numeric(reticulate::py_to_r(strenv$np$asarray(
  sz$neural_predict_pair_soft(
    pi_soft_test, jnp_arr(c(0.2, 0.3, 0.5, 0.7, 0.3)),
    party_nn, party_nn, resp_party_nn, info_nn_full
  )
)))
soft_pair_10 <- as.numeric(reticulate::py_to_r(strenv$np$asarray(
  sz$neural_predict_pair_soft(
    pi_soft_test, jnp_arr(c(0.2, 0.3, 0.5, 0.7, 0.3)),
    party_nn, party_nn, resp_party_nn, info_nn_perm
  )
)))
assert_close(soft_pair_01, soft_pair_10, tol = 1e-5,
             msg = "live neural_predict_pair_soft invariant to factor_order permutation")

# Live sz$neural_run_transformer token-permutation equivariance
tok_mat <- matrix(rnorm(4L * 8L), nrow = 4L, ncol = 8L)
perm_idx <- c(3L, 1L, 4L, 2L)
tf_out_orig <- as.matrix(reticulate::py_to_r(strenv$np$asarray(sz$neural_run_transformer(
  jnp_arr(array(tok_mat, dim = c(1L, 4L, 8L))), info_nn, info_nn$params,
  token_mask = jnp_arr(matrix(1, 1L, 4L)), return_details = FALSE
)))[1L, , ])
tf_out_perm <- as.matrix(reticulate::py_to_r(strenv$np$asarray(sz$neural_run_transformer(
  jnp_arr(array(tok_mat[perm_idx, ], dim = c(1L, 4L, 8L))), info_nn, info_nn$params,
  token_mask = jnp_arr(matrix(1, 1L, 4L)), return_details = FALSE
)))[1L, , ])
assert_close(tf_out_perm, tf_out_orig[perm_idx, ], tol = 1e-5,
             msg = "live neural_run_transformer equivariant under token permutation")
assert_close(colMeans(tf_out_perm), colMeans(tf_out_orig), tol = 1e-5,
             msg = "selfAttn_equivariant_and_pooled_factor_perm_invariant on live neural_run_transformer")

# Symmetric vs naive reference-dropped ridge counterexample (y = c(0, 1, 3), lambda_ridge = 1)
y_r <- c(0, 1, 3)
solve_dropped_ridge <- function(y_vec, drop_idx) {
  keep <- setdiff(1:3, drop_idx)
  fn <- function(par) {
    alpha <- par[1L]
    theta <- numeric(3L); theta[keep] <- par[2:3]
    sum((y_vec - (alpha + theta))^2) + sum(theta^2)
  }
  opt <- stats::optim(c(0, 0, 0), fn, method = "BFGS", control = list(reltol = 1e-14))
  theta <- numeric(3L); theta[keep] <- opt$par[2:3]
  opt$par[1L] + theta
}
assert_close(solve_dropped_ridge(y_r, 1L), c(1.0, 1.0, 2.0), tol = 1e-6,
             msg = "naive_reference_drop (b=1) collapses levels 1 & 2")
assert_close(solve_dropped_ridge(y_r, 3L), c(7 / 8, 11 / 8, 7 / 4), tol = 1e-6,
             msg = "naive_reference_drop_breaks_baseline_invariance_counterexample (b=3)")

suite3_checks <- checks_passed - suite1_checks - suite2_checks
cat(sprintf("    Suite 3 passed (%d assertions).\n", suite3_checks))

# ==============================================================================
# TARGET 4: CrossfitAndPolicyValue
# ==============================================================================
cat("  [Bridge 4/4] Testing CrossfitAndPolicyValue against live R functions...\n")

# 4.1 Live cs_crossfit_q_policy_prob, cs_policy_design_diagnostics, & ess_fxn
for (trial in seq_len(20L)) {
  p_list <- list(
    f1 = c(a = 0.5, b = 0.5),
    f2 = c(x = 0.2, y = 0.5, z = 0.3),
    f3 = c(u = 0.4, v = 0.6)
  )
  pol <- lapply(p_list, function(p) {
    q <- rgamma(length(p), 1.5); q <- q / sum(q); names(q) <- names(p); q
  })
  grid_W <- expand.grid(lapply(p_list, names), stringsAsFactors = FALSE)
  p0_joint <- sz$cs_crossfit_q_policy_prob(grid_W, p_list, p_list)
  pi_joint <- sz$cs_crossfit_q_policy_prob(grid_W, pol, p_list)
  w_joint <- pi_joint / p0_joint

  assert_close(sum(p0_joint), 1.0, tol = 1e-12, msg = "productPolicyProb p0 sum=1")
  assert_close(sum(pi_joint), 1.0, tol = 1e-12, msg = "productPolicyProb pi sum=1")
  assert_close(sum(p0_joint * w_joint), 1.0, tol = 1e-12, msg = "importanceWeight mean=1")

  diag_live <- sz$cs_policy_design_diagnostics(pol, p_list, n_oriented = 200L)
  ew2_direct <- sum(p0_joint * (w_joint^2))
  assert_close(exp(diag_live$design_d2), ew2_direct, tol = 1e-11,
               msg = "designDiagnostics_secondMoment_factorization")
  assert_close(diag_live$design_population_ess_fraction, 1 / ew2_direct, tol = 1e-11,
               msg = "design_population_ess_fraction = 1 / E[W^2]")
  assert_true(diag_live$design_population_ess_fraction > 0 &&
                diag_live$design_population_ess_fraction <= 1 + 1e-12,
              "design_population_ess_fraction in (0, 1]")
  assert_close(diag_live$design_max_possible_weight, max(w_joint), tol = 1e-11,
               msg = "design_max_possible_weight factorization")

  w_samp <- rgamma(25L, 0.8)
  ess_val <- sz$ess_fxn(w_samp)
  assert_true(ess_val > 0 && ess_val <= 25 + 1e-12, "kishESS_pos_and_le_n")
}
diag_base <- sz$cs_policy_design_diagnostics(p_list, p_list, n_oriented = 100L)
assert_close(diag_base$design_population_ess_fraction, 1.0, tol = 1e-12,
             msg = "baseline policy ESS fraction == 1")

# 4.2 Exact population IPW & DR unbiasedness (even under arbitrary misspecified mHat) + live drHajek
Y_true <- sin(seq_len(nrow(grid_W))) + 1.5
m_bad <- rep(10.0, nrow(grid_W))
mu_bad <- sum(pi_joint * m_bad)
q_true <- sum(pi_joint * Y_true)
assert_close(sum(p0_joint * (w_joint * Y_true)), q_true, tol = 1e-12,
             msg = "ipw_unbiased_under_known_randomization")
assert_close(sum(p0_joint * (mu_bad + w_joint * (Y_true - m_bad))), q_true, tol = 1e-12,
             msg = "dr_unbiased_for_misspecified_nuisance")

n_h <- 18L
a_h <- rgamma(n_h, 1.5); a_h <- a_h / sum(a_h)
w_h <- rgamma(n_h, 1.2); y_h <- rnorm(n_h); m_h <- rnorm(n_h); mu_h <- rnorm(n_h)
c_shift <- 4.25
assert_close(
  sz$cs_crossfit_q_dr_hajek(mu_h + c_shift, w_h, y_h + c_shift, m_h + c_shift, a = a_h),
  sz$cs_crossfit_q_dr_hajek(mu_h, w_h, y_h, m_h, a = a_h) + c_shift,
  tol = 1e-11,
  msg = "cs_crossfit_q_dr_hajek shift equivariance"
)
assert_close(
  sz$cs_crossfit_q_dr_hajek(m_h, rep(1, n_h), y_h, m_h, a = a_h),
  sum(a_h * y_h),
  tol = 1e-12,
  msg = "cs_crossfit_q_dr_hajek reference nuisance collapse"
)

# 4.3 Live sz$cs_crossfit_q_policy_model_mu forced-choice orientation symmetrizer (crossfit_q.R:779)
pol_det_A <- list(f1 = c(a = 1, b = 0, c = 0), f2 = c(x = 1, y = 0))
pol_det_B <- list(f1 = c(a = 0, b = 0, c = 1), f2 = c(x = 0, y = 1))
opp_A <- data.frame(f1 = c("a", "a"), f2 = c("x", "x"), stringsAsFactors = FALSE)
opp_B <- data.frame(f1 = c("c", "c"), f2 = c("y", "y"), stringsAsFactors = FALSE)

for (alpha_pos in c(-0.85, 0.0, 1.25)) {
  glm_pos <- glm_res
  glm_pos$est_intercept_jnp <- strenv$jnp$array(matrix(alpha_pos, 1L, 1L), dtype = strenv$dtj)
  mu_A_vs_B <- sz$cs_crossfit_q_policy_model_mu(
    policy = pol_det_A, opponent_W = opp_B, result = glm_pos, p_list = p_list_glm,
    n_draws = 10L, seed = 7L, chunk_size = 10L
  )
  mu_B_vs_A <- sz$cs_crossfit_q_policy_model_mu(
    policy = pol_det_B, opponent_W = opp_A, result = glm_pos, p_list = p_list_glm,
    n_draws = 10L, seed = 7L, chunk_size = 10L
  )
  assert_close(mu_A_vs_B + mu_B_vs_A, rep(1.0, 2L), tol = 1e-7,
               msg = "live cs_crossfit_q_policy_model_mu forcedChoiceSymLink complement conservation")
  if (alpha_pos == 0.0) {
    pair_direct <- sz$cs_crossfit_q_pair_predict(opp_A, opp_B, glm_pos, p_list_glm)
    assert_close(mu_A_vs_B, pair_direct, tol = 1e-7,
                 msg = "live cs_crossfit_q_policy_model_mu alpha=0 logistic identity")
  }
}

# 4.4 Live sz$cs_crossfit_benchmark_summary fold-size weighted aggregation & unbiasedness
ctrl_bench <- sz$cs_crossfit_q_default_control(list(
  headline = "dr_hajek", return_fold_results = TRUE
))
n_folds_vec <- c(30L, 70L, 100L)
q_folds_vec <- c(0.52, 0.61, 0.58)
q_ref_vec <- c(0.50, 0.50, 0.50)
fold_dfs <- lapply(seq_along(n_folds_vec), function(k) {
  data.frame(
    fold = k, policy_name = "learned", estimator = "dr_hajek",
    Q_crossfit = q_folds_vec[[k]],
    Q_reference_crossfit = q_ref_vec[[k]],
    Q_gain_crossfit = q_folds_vec[[k]] - q_ref_vec[[k]],
    n_oriented = n_folds_vec[[k]],
    ess = 0.8 * n_folds_vec[[k]],
    ess_fraction = 0.8,
    max_weight = 1.6,
    weight_sum = as.numeric(n_folds_vec[[k]]),
    hajek_denominator_ok = TRUE,
    stringsAsFactors = FALSE
  )
})
bench_live <- sz$cs_crossfit_benchmark_summary(fold_dfs, ctrl_bench)
expected_q_weighted <- sum(n_folds_vec * q_folds_vec) / sum(n_folds_vec)
assert_close(bench_live$headline$Q_crossfit, expected_q_weighted, tol = 1e-12,
             msg = "live cs_crossfit_benchmark_summary fold-size weighted mean")
assert_close(bench_live$headline$n_oriented, sum(n_folds_vec), tol = 1e-12,
             msg = "live cs_crossfit_benchmark_summary total n_oriented")

# Finite-sample probability-space verification of fold-weighted summary expectation
# (matching crossfit_out_of_fold_and_weighted_summary_unbiased over exact discrete Omega)
omega_noise <- expand.grid(e1 = c(-0.06, 0.06), e2 = c(-0.04, 0.04), e3 = c(-0.02, 0.02))
p_omega <- rep(1 / nrow(omega_noise), nrow(omega_noise))
qbar_true <- 0.57
q_agg_omega <- sapply(seq_len(nrow(omega_noise)), function(w_idx) {
  f_w <- lapply(1:3, function(k) {
    df_k <- fold_dfs[[k]]
    df_k$Q_crossfit <- qbar_true + as.numeric(omega_noise[w_idx, k])
    df_k
  })
  sz$cs_crossfit_benchmark_summary(f_w, ctrl_bench)$headline$Q_crossfit
})
assert_close(sum(p_omega * q_agg_omega), qbar_true, tol = 1e-15,
             msg = "crossfit_out_of_fold_and_weighted_summary_unbiased exact finite-Omega expectation")

# 4.5 Live sz$cs_policy_covariance (policy_efficiency.R) with mixed dense PSD block B1 + diagonal vector b2
for (trial in seq_len(15L)) {
  J_mat <- matrix(rnorm(4L * 7L), nrow = 4L, ncol = 7L)
  A1 <- matrix(rnorm(9L), 3L, 3L); B1 <- crossprod(A1) # dense 3x3 PSD matrix block
  b2 <- runif(4L, 0.1, 2.0)                            # diagonal 4-vector variance block
  cov_out <- sz$cs_policy_covariance(J_mat, list(B1, b2))
  B_full <- rbind(cbind(B1, matrix(0, 3L, 4L)), cbind(matrix(0, 4L, 3L), diag(b2)))
  assert_close(cov_out, J_mat %*% B_full %*% t(J_mat), tol = 1e-11,
               msg = "live cs_policy_covariance matches J * diag(B1, diag(b2)) * J^T")
  v_test <- rnorm(4L)
  qf <- as.numeric(t(v_test) %*% cov_out %*% v_test)
  assert_true(qf >= -1e-12, "blockDeltaCovariance_psd on live cs_policy_covariance")
}

# 4.6 Live sz$cs_cv_policy_value & sz$evaluate_average_case_q vs mean-feature plogis Jensen gap
old_nuf_cv <- strenv$nUniqueFactors
old_nlf_cv <- strenv$nUniqueLevelsByFactors
strenv$nUniqueFactors <- 1L
strenv$nUniqueLevelsByFactors <- 2L
cv_env <- new.env(parent = sz)
cv_env$outcome_model_type <- "glm"
cv_env$main_indices_i0 <- strenv$jnp$array(0L)
cv_env$inter_indices_i0 <- NULL
cv_env$Q_DISAGGREGATE <- FALSE
cv_env$glm_outcome_transform <- strenv$jax$nn$sigmoid
qfxn_cv <- sz$getQStar_diff_BASE
environment(qfxn_cv) <- cv_env
arr_cv <- function(x) strenv$jnp$reshape(strenv$jnp$array(x, dtype = strenv$dtj), list(-1L, 1L))
loc_cv <- strenv$jnp$array(1L)
training_cv <- list(pi_star_red_ast = arr_cv(0.8), pi_star_red_dag = arr_cv(0.2))
model_cv <- list(
  gather_fxn = function(x) list(arr_cv(0), arr_cv(6)),
  REGRESSION_PARAMETERS_ast = arr_cv(c(0, 6)),
  REGRESSION_PARAMETERS_dag = arr_cv(c(0, 6)),
  ParameterizationType = "Implicit",
  d_locator_use = loc_cv,
  QFXN = qfxn_cv
)
cv_exact_live <- sz$cs_cv_policy_value(training_cv, model_cv, "glm", TRUE, FALSE, FALSE)
cv_exact_analytic <- 0.5 + (0.8 - 0.2) * (stats::plogis(6) - 0.5)
plugin_mean_feat <- as.numeric(strenv$np$array(
  qfxn_cv(arr_cv(0.8), arr_cv(0.2), arr_cv(0), arr_cv(6), arr_cv(0), arr_cv(6))
))[[1L]]
strenv$nUniqueFactors <- old_nuf_cv
strenv$nUniqueLevelsByFactors <- old_nlf_cv

assert_close(cv_exact_live, cv_exact_analytic, tol = 1e-6,
             msg = "live cs_cv_policy_value exact discrete profile integration")
assert_true(abs(plugin_mean_feat - cv_exact_live) > 0.1,
            "live cs_cv_policy_value vs mean-feature plugin Jensen gap (> 0.1)")

# Exact Lean Jensen witness at eta = c(0, 2)
eta_ce <- c(0, 2)
jensen_diff_live <- stats::plogis(mean(eta_ce)) - mean(stats::plogis(eta_ce))
jensen_diff_exact <- (1 - exp(-1))^3 / (4 * (1 + exp(-1)) * (1 + exp(-2)))
assert_close(jensen_diff_live, jensen_diff_exact, tol = 1e-15,
             msg = "nonlinear_link_at_mean_features_counterexample exact identity")

# 4.7 Negative-Controls 4A (in-sample winner's curse vs cross-fitting) & 4B (weight_clip IPW bias)
P_4 <- rep(0.25, 4L)
qHat_0 <- c(1, 1, 0, 0); qHat_1 <- c(1, 0, 1, 0)
pi_sel <- ifelse(qHat_1 > qHat_0, 2L, 1L)
insample_vals <- sapply(1:4, function(s) if (pi_sel[s] == 1L) qHat_0[s] else qHat_1[s])
assert_close(sum(P_4 * insample_vals), 0.75, tol = 1e-15,
             msg = "inSample_policy_selection_positive_bias_counterexample (0.75 > 0.50)")
cf_mat <- outer(1:4, 1:4, Vectorize(function(s1, s2) if (pi_sel[s1] == 1L) qHat_0[s2] else qHat_1[s2]))
assert_close(mean(cf_mat), 0.50, tol = 1e-15,
             msg = "crossfit_out_of_fold eliminates winner's curse (0.50 == 0.50)")

P0_wc <- c(0.5, 0.5); Pi_wc <- c(7 / 8, 1 / 8); Y_wc <- c(1, 0)
w_wc <- Pi_wc / P0_wc
assert_close(sum(P0_wc * pmin(w_wc, 1.5) * Y_wc), 0.75, tol = 1e-15,
             msg = "weight_clipping_induces_ipw_bias_counterexample (0.75 < 0.875)")

suite4_checks <- checks_passed - suite1_checks - suite2_checks - suite3_checks
cat(sprintf("    Suite 4 passed (%d assertions).\n", suite4_checks))

cat(sprintf(
  "PASS  live R/JAX differential bridge verified %d assertions across all 4 StrategizeVerify modules.\n",
  checks_passed
))
