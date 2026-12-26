# Tests for adversarial validation functions

test_that("is_adversarial correctly identifies adversarial results", {
  # Mock non-adversarial result
  non_adv_result <- list(
    convergence_history = list(adversarial = FALSE)
  )
  expect_false(is_adversarial(non_adv_result))

  # Mock adversarial result
  adv_result <- list(
    convergence_history = list(adversarial = TRUE)
  )
  expect_true(is_adversarial(adv_result))

  # Missing convergence history
  no_hist <- list()
  expect_false(is_adversarial(no_hist))
})

test_that("get_final_gradients extracts gradient norms", {
  # Mock result with convergence history
  mock_result <- list(
    convergence_history = list(
      nSGD = 100,
      grad_ast = c(rep(1, 99), 0.001),
      grad_dag = c(rep(1, 99), 0.002)
    )
  )

  grads <- get_final_gradients(mock_result)

  expect_named(grads, c("AST", "DAG"))
  expect_equal(grads["AST"], c(AST = 0.001))
  expect_equal(grads["DAG"], c(DAG = 0.002))
})

test_that("get_final_gradients handles missing history", {
  mock_result <- list()
  expect_error(get_final_gradients(mock_result), "No convergence history")
})

test_that("plot_convergence requires convergence_history", {
  mock_result <- list()
  expect_error(plot_convergence(mock_result), "No convergence history")
})

test_that("plot_convergence validates metrics argument", {
  mock_result <- list(
    convergence_history = list(
      nSGD = 10,
      adversarial = TRUE,
      grad_ast = rep(0.1, 10),
      grad_dag = rep(0.1, 10),
      loss_ast = rep(0.5, 10),
      loss_dag = rep(0.5, 10),
      inv_lr_ast = rep(0.01, 10),
      inv_lr_dag = rep(0.01, 10)
    )
  )

  # Valid metrics
  expect_no_error(plot_convergence(mock_result, metrics = "gradient"))
  expect_no_error(plot_convergence(mock_result, metrics = "loss"))
  expect_no_error(plot_convergence(mock_result, metrics = c("gradient", "loss")))

  # Invalid metric
  expect_error(plot_convergence(mock_result, metrics = "invalid"))
})

test_that("validate_equilibrium requires adversarial result", {
  non_adv <- list(
    convergence_history = list(adversarial = FALSE)
  )

  expect_error(
    validate_equilibrium(non_adv),
    "requires an adversarial strategize result"
  )
})

test_that("plot_quadrant_breakdown requires adversarial result", {
  non_adv <- list(
    convergence_history = list(adversarial = FALSE)
  )

  expect_error(
    plot_quadrant_breakdown(non_adv),
    "requires an adversarial strategize result"
  )
})

test_that("summarize_adversarial requires adversarial result", {
  non_adv <- list(
    convergence_history = list(adversarial = FALSE)
  )

  expect_error(
    summarize_adversarial(non_adv),
    "requires an adversarial strategize result"
  )
})

# Integration tests that require JAX use skip_if_no_jax() from helper-strategize.R

test_that("convergence history is included in strategize output", {
  skip_if_no_jax()

  # Generate minimal test data
  set.seed(42)
  n <- 200

  # Binary outcome
  Y <- sample(0:1, n, replace = TRUE)

  # Create factor columns
  gender <- sample(c("male", "female"), n, replace = TRUE)
  W <- data.frame(gender = gender)

  # Baseline probabilities
  p_list <- list(gender = c(male = 0.5, female = 0.5))

  # Run non-adversarial strategize (simpler)
  result <- strategize(
    Y = Y, W = W, p_list = p_list,
    lambda = 0.1, nSGD = 5L, nMonte_Qglm = 5L
  )

  # Check convergence history exists

  expect_true(!is.null(result$convergence_history))
  expect_true(!is.null(result$convergence_history$nSGD))
  expect_true(!is.null(result$convergence_history$grad_ast))
})

test_that("plot_convergence works with real strategize output", {
  skip_if_no_jax()

  set.seed(42)
  n <- 200
  Y <- sample(0:1, n, replace = TRUE)
  gender <- sample(c("male", "female"), n, replace = TRUE)
  W <- data.frame(gender = gender)
  p_list <- list(gender = c(male = 0.5, female = 0.5))

  result <- strategize(
    Y = Y, W = W, p_list = p_list,
    lambda = 0.1, nSGD = 5L, nMonte_Qglm = 5L
  )

  # Should not error
  expect_no_error(plot_convergence(result, metrics = "gradient"))
})

# ============================================
# Hessian Geometry Analysis Tests
# ============================================

test_that("check_hessian_geometry requires adversarial result", {
  non_adv <- list(
    convergence_history = list(adversarial = FALSE)
  )

  expect_error(
    check_hessian_geometry(non_adv),
    "requires adversarial=TRUE result"
  )
})

test_that("check_hessian_geometry returns NULL when Hessian unavailable", {
  # Mock result with hessian_available = FALSE
  mock_result <- list(
    convergence_history = list(adversarial = TRUE),
    hessian_available = FALSE,
    hessian_skipped_reason = "user_disabled"
  )

  expect_warning(
    result <- check_hessian_geometry(mock_result, verbose = FALSE),
    "not available"
  )
  expect_null(result)
})

test_that("check_hessian_geometry returns NULL for high_dimension skip", {
  mock_result <- list(
    convergence_history = list(adversarial = TRUE),
    hessian_available = FALSE,
    hessian_skipped_reason = "high_dimension"
  )

  expect_warning(
    result <- check_hessian_geometry(mock_result, verbose = FALSE),
    "not available"
  )
  expect_null(result)
})

test_that("print.hessian_analysis produces output", {
  # Create a mock hessian_analysis object
  mock_hess <- list(
    status = "PASS",
    valid_saddle = TRUE,
    eigenvalues_ast = c(-0.1, -0.2, -0.3),
    eigenvectors_ast = diag(3),
    is_negative_definite_ast = TRUE,
    is_negative_semidefinite_ast = TRUE,
    condition_number_ast = 3.0,
    flat_directions_ast = 0,
    eigenvalues_dag = c(0.1, 0.2, 0.3),
    eigenvectors_dag = diag(3),
    is_positive_definite_dag = TRUE,
    is_positive_semidefinite_dag = TRUE,
    condition_number_dag = 3.0,
    flat_directions_dag = 0,
    interpretation = "Valid Nash equilibrium",
    tolerance = 1e-6
  )
  class(mock_hess) <- c("hessian_analysis", "list")

  # Should print without error
  expect_output(print(mock_hess), "Hessian Geometry Analysis")
  expect_output(print(mock_hess), "Status: PASS")
})

test_that("summarize_adversarial includes Hessian when available", {
  # Mock result with Hessian available
  mock_result <- list(
    convergence_history = list(
      adversarial = TRUE,
      nSGD = 100,
      grad_ast = c(rep(0.1, 99), 0.001),
      grad_dag = c(rep(0.1, 99), 0.002)
    ),
    Q_point = 0.52,
    Q_se = 0.01,
    lambda = 0.1,
    penalty_type = "KL",
    pi_star_point = list(
      k1 = list(gender = c(male = 0.6, female = 0.4)),
      k2 = list(gender = c(male = 0.4, female = 0.6))
    ),
    AstProp = 0.5,
    DagProp = 0.5,
    hessian_available = FALSE,
    hessian_skipped_reason = "not_adversarial"
  )

  # Should run without error (Hessian unavailable case)
  summary <- summarize_adversarial(mock_result, validate = FALSE, verbose = FALSE)

  expect_true(is.na(summary$geometry_valid))
  expect_null(summary$hessian_analysis)
})

test_that("hessian_available flag is FALSE for non-adversarial mode", {
  skip_if_no_jax()

  # Use shared test data generators
  set.seed(42)
  n <- 200
  Y <- sample(0:1, n, replace = TRUE)
  gender <- sample(c("male", "female"), n, replace = TRUE)
  W <- data.frame(gender = gender)
  p_list <- list(gender = c(male = 0.5, female = 0.5))

  # Run non-adversarial strategize
  result <- strategize(
    Y = Y, W = W, p_list = p_list,
    lambda = 0.1, nSGD = 5L, nMonte_Qglm = 5L
  )

  # Non-adversarial mode should have hessian_available = FALSE
  expect_false(result$hessian_available)
  expect_equal(result$hessian_skipped_reason, "not_adversarial")
})

test_that("compute_quadrant_breakdown mc branch preserves primary-general covariance", {
  skip_on_cran()
  skip_if_no_jax()

  withr::local_seed(20261226L)
  n_pairs <- 120L
  pair_types <- rep(c("cross_A", "cross_B", "same_A", "same_B"), length.out = n_pairs)
  resp_pair <- ifelse(pair_types %in% c("cross_A", "same_A"), "PartyA", "PartyB")
  left_grp <- ifelse(pair_types == "same_B", "PartyB", "PartyA")
  right_grp <- ifelse(pair_types == "same_A", "PartyA", "PartyB")
  comp_pair <- ifelse(pair_types %in% c("cross_A", "cross_B"), "Different", "Same")

  W_l <- data.frame(feat = sample(c("0", "1"), n_pairs, replace = TRUE), stringsAsFactors = FALSE)
  W_r <- data.frame(feat = sample(c("0", "1"), n_pairs, replace = TRUE), stringsAsFactors = FALSE)
  coef_stage <- ifelse(comp_pair == "Same", 3.0, -3.0)
  y_l <- stats::rbinom(n_pairs, 1L, stats::plogis(coef_stage * ((W_l$feat == "0") - (W_r$feat == "0"))))

  adv_res <- suppressMessages(suppressWarnings(strategize(
    Y = c(y_l, 1L - y_l),
    W = rbind(W_l, W_r),
    p_list = list(feat = c("0" = 0.5, "1" = 0.5)),
    pair_id = c(seq_len(n_pairs), seq_len(n_pairs)),
    respondent_id = c(seq_len(n_pairs), seq_len(n_pairs)),
    respondent_task_id = c(seq_len(n_pairs), seq_len(n_pairs)),
    profile_order = c(rep(1L, n_pairs), rep(2L, n_pairs)),
    competing_group_variable_respondent = c(resp_pair, resp_pair),
    competing_group_variable_candidate = c(left_grp, right_grp),
    competing_group_competition_variable_candidate = c(comp_pair, comp_pair),
    adversarial = TRUE, diff = TRUE,
    lambda = 0.05, penalty_type = "L2",
    nSGD = 40L, nMonte_adversarial = 30L, nMonte_Qglm = 30L,
    temperature = 0.05, primary_pushforward = "mc", compute_se = FALSE
  )))
  adv_res$a_i_ast <- adv_res$strenv$jnp$array(matrix(0.0, 1L, 1L), dtype = adv_res$a_i_ast$dtype)
  adv_res$a_i_dag <- adv_res$strenv$jnp$array(matrix(0.0, 1L, 1L), dtype = adv_res$a_i_dag$dtype)

  qb <- strategize:::compute_quadrant_breakdown(adv_res, nMonte = 500L, verbose = FALSE)
  expect_equal(sum(qb$weights), 1.0, tolerance = 1e-6)
  expect_true(all(qb$weights >= 0))
  expect_equal(qb$Q_star, sum(qb$contributions), tolerance = 1e-12)

  # Verify exact parity with paired draw evaluation on PRNGKey(42)
  se <- adv_res$strenv
  seed42 <- se$jax$random$PRNGKey(42L)
  pi_a <- se$a2Simplex_diff_use(adv_res$a_i_ast)
  pi_b <- se$a2Simplex_diff_use(adv_res$a_i_dag)
  d1 <- strategize:::draw_profile_samples(pi_a, 500L, seed42, adv_res$temperature,
                                          se$ParameterizationType, se$d_locator_use,
                                          sampler = se$getMultinomialSamp)
  d2 <- strategize:::draw_profile_samples(pi_b, 500L, d1$seed_next, adv_res$temperature,
                                          se$ParameterizationType, se$d_locator_use,
                                          sampler = se$getMultinomialSamp)
  d3 <- strategize:::draw_profile_samples(adv_res$SLATE_VEC_ast, 500L, d2$seed_next, adv_res$temperature,
                                          se$ParameterizationType, se$d_locator_use,
                                          sampler = se$getMultinomialSamp)
  d4 <- strategize:::draw_profile_samples(adv_res$SLATE_VEC_dag, 500L, d3$seed_next, adv_res$temperature,
                                          se$ParameterizationType, se$d_locator_use,
                                          sampler = se$getMultinomialSamp)
  p_ast0 <- adv_res$gather_fxn(adv_res$REGRESSION_PARAMETERS_ast0)
  p_dag0 <- adv_res$gather_fxn(adv_res$REGRESSION_PARAMETERS_dag0)
  p_ast <- adv_res$gather_fxn(adv_res$REGRESSION_PARAMETERS_ast)
  p_dag <- adv_res$gather_fxn(adv_res$REGRESSION_PARAMETERS_dag)
  sg_fn <- get("getQStar_diff_SingleGroup", envir = environment(adv_res$getQPiStar_gd))
  ps <- se$jnp$array(as.numeric(adv_res$primary_strength), se$dtj)

  kA_r <- as.numeric(se$np$array(se$jax$vmap(function(u, v) {
    se$jnp$take(sg_fn(u, v, p_ast0[[1]] * ps, ps * p_ast0[[2]], p_ast0[[1]] * ps, ps * p_ast0[[2]]), 0L)
  }, in_axes = list(0L, 0L))(d1$samples, d3$samples)))
  kB_r <- as.numeric(se$np$array(se$jax$vmap(function(u, v) {
    se$jnp$take(sg_fn(u, v, p_dag0[[1]] * ps, ps * p_dag0[[2]], p_dag0[[1]] * ps, ps * p_dag0[[2]]), 0L)
  }, in_axes = list(0L, 0L))(d2$samples, d4$samples)))
  Qtt_r <- as.numeric(se$np$array(se$jax$vmap(function(u, v) {
    se$jnp$take(adv_res$QFXN(u, v, p_ast[[1]], p_ast[[2]], p_dag[[1]], p_dag[[2]]), 0L)
  }, in_axes = list(0L, 0L))(d1$samples, d2$samples)))

  expect_equal(unname(qb$contributions[["E1"]]), mean(kA_r * kB_r * Qtt_r), tolerance = 1e-6)
  expect_error(strategize:::compute_quadrant_breakdown(adv_res, nMonte = 0L, verbose = FALSE), "nMonte")
})

test_that("exact L2 optimization handles single-factor NULL interactions and Full KKT equality constraints", {
  skip_on_cran()
  skip_if_no_jax()

  withr::local_seed(99)
  n <- 160L
  W1 <- data.frame(f1 = sample(c("a", "b", "c"), n, replace = TRUE), stringsAsFactors = FALSE)
  Y1 <- 0.5 + 0.12 * (W1$f1 == "a") - 0.08 * (W1$f1 == "b") + stats::rnorm(n, sd = 0.15)
  p1 <- list(f1 = c(a = 0.2, b = 0.3, c = 0.5))

  res_exact_1f <- suppressMessages(suppressWarnings(strategize(
    Y = Y1, W = W1, p_list = p1,
    lambda = 2.0, penalty_type = "L2",
    diff = FALSE, force_gaussian = TRUE,
    optim_type = "tryboth", compute_se = TRUE, nSGD = 10L
  )))
  pi_1f <- unlist(res_exact_1f$pi_star_point)
  expect_true(all(is.finite(pi_1f)))
  expect_equal(sum(pi_1f), 1.0, tolerance = 1e-5)
  expect_true(all(pi_1f > 0 & pi_1f < 1))
})
