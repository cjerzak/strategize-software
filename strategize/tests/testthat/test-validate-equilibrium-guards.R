test_that("validate_equilibrium validates nMonte and seed", {
  skip_on_cran()

  expect_error(validate_equilibrium(list(), nMonte = 0), "nMonte must be")
  expect_error(validate_equilibrium(list(), resolution = 0), "resolution must be")
  expect_error(validate_equilibrium(list(), seed = -1), "seed must be")
})

test_that("validate_equilibrium errors on missing Q function", {
  skip_on_cran()

  mock_result <- list(
    convergence_history = list(adversarial = TRUE),
    FullGetQStar_ = NULL,
    strenv = list(jnp = 1)
  )

  expect_error(validate_equilibrium(mock_result), "Result does not contain Q function")
})

test_that("validate_equilibrium errors when JAX is unavailable", {
  skip_on_cran()

  mock_result <- list(
    convergence_history = list(adversarial = TRUE),
    FullGetQStar_ = function() NULL,
    strenv = list()
  )

  expect_error(validate_equilibrium(mock_result), "JAX environment not available")
})

test_that("validate_equilibrium grid search batches objective evaluations", {
  body_validate <- paste(deparse(body(validate_equilibrium)), collapse = "\n")
  body_grid <- paste(deparse(body(find_best_response_grid)), collapse = "\n")
  body_random <- paste(deparse(body(find_best_response_random)), collapse = "\n")

  expect_true(grepl("strenv\\$jax\\$vmap", body_validate, perl = TRUE))
  expect_true(grepl("batch_ast", body_grid, fixed = TRUE))
  expect_true(grepl("batch_dag", body_grid, fixed = TRUE))
  expect_true(grepl("batch_ast", body_random, fixed = TRUE))
  expect_true(grepl("batch_dag", body_random, fixed = TRUE))
  expect_false(grepl("eval_Q\\(", body_grid, perl = TRUE))
  expect_false(grepl("eval_Q\\(", body_random, perl = TRUE))
  expect_false(grepl("for\\s*\\(", body_grid, perl = TRUE))
  expect_false(grepl("for\\s*\\(", body_random, perl = TRUE))
})

test_that("validate_equilibrium detects saturated suboptimal logits and certifies interior equilibrium", {
  skip_on_cran()
  skip_if_no_jax()

  withr::local_seed(20261226L)
  n_pairs <- 60L
  pair_types <- rep(c("cross_A", "cross_B", "same_A", "same_B"), length.out = n_pairs)
  resp_pair <- ifelse(pair_types %in% c("cross_A", "same_A"), "PartyA", "PartyB")
  left_grp <- ifelse(pair_types == "same_B", "PartyB", "PartyA")
  right_grp <- ifelse(pair_types == "same_A", "PartyA", "PartyB")
  comp_pair <- ifelse(pair_types %in% c("cross_A", "cross_B"), "Different", "Same")

  W_l <- data.frame(feat = sample(c("0", "1"), n_pairs, replace = TRUE), stringsAsFactors = FALSE)
  W_r <- data.frame(feat = sample(c("0", "1"), n_pairs, replace = TRUE), stringsAsFactors = FALSE)
  y_l <- stats::rbinom(n_pairs, 1L, stats::plogis(2.2 * ((W_l$feat == "0") - (W_r$feat == "0"))))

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
    nSGD = 260L, learning_rate_max = 0.35,
    nMonte_adversarial = 60L, nMonte_Qglm = 60L,
    primary_pushforward = "mc", compute_se = FALSE
  )))

  eq_good <- validate_equilibrium(
    adv_res, method = "grid", resolution = 35L, tolerance = 0.02,
    nMonte = 500L, plot = FALSE, verbose = FALSE, seed = 1L
  )
  expect_true(isTRUE(eq_good$is_equilibrium))

  # Saturated suboptimal logit a_i_ast = -12.0 outside local [-14, -10] window must be rejected
  adv_sat <- adv_res
  adv_sat$a_i_ast <- adv_res$strenv$jnp$array(
    matrix(-12.0, nrow = 1L, ncol = 1L),
    dtype = adv_res$a_i_ast$dtype
  )
  eq_sat <- validate_equilibrium(
    adv_sat, method = "grid", resolution = 25L, tolerance = 0.02,
    nMonte = 500L, plot = FALSE, verbose = FALSE, seed = 1L
  )
  expect_false(isTRUE(eq_sat$is_equilibrium))
  expect_gt(eq_sat$br_error_ast, 0.08)

  # Non-finite strategy inputs must error explicitly
  adv_nan <- adv_res
  adv_nan$a_i_ast <- adv_res$strenv$jnp$array(
    matrix(NaN, nrow = 1L, ncol = 1L),
    dtype = adv_res$a_i_ast$dtype
  )
  expect_error(
    validate_equilibrium(adv_nan, plot = FALSE, verbose = FALSE),
    "finite"
  )
})
