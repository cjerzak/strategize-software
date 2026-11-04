test_that('nominal summary ignores arbitrary codes and retains sample information', {
  summarize <- strategize:::neural_covariate_distribution_summary
  a <- c(rep(1, 7), rep(2, 3), 3, 999)
  b <- c(rep(55, 7), rep(-8, 3), 400, -999)
  present <- c(rep(1, 11), 0)
  left <- summarize(a, present, 1L, 2L)
  right <- summarize(b, present, 1L, 2L)
  expect_identical(left, right)
  expect_length(left$metadata, 15L)
  expect_equal(unname(left$metadata['n_present_log']), log1p(11))
  expect_equal(unname(left$metadata['missing_rate']), 1/12)
  expect_equal(unname(left$metadata['unique_count_log']), log1p(3))
  expect_equal(unname(left$metadata[5:14]), rep(0, 10))
  expect_identical(left$stats, strategize:::neural_default_covariate_value_stats_row())
  expect_false(identical(summarize(a, present, 1L, 1L), summarize(b, present, 1L, 1L)))
  expect_identical(summarize(a, present), summarize(a, present, 1L, 1L))
  for (type in c(0L, 2L)) {
    expect_identical(summarize(a, present, type, 2L), summarize(a, present, type, 1L))
    expect_false(identical(summarize(a, present, type, 2L), summarize(b, present, type, 2L)))
  }
  expect_identical(summarize(a, rep(0, 12), 1L, 2L), summarize(b, rep(0, 12), 1L, 2L))
  expect_error(summarize(a, present, 3L, 2L), 'one numeric')
})

test_that('compact summaries respect missing masks, row subsets and experiment membership', {
  sz <- asNamespace('strategize')
  block <- function(values, experiment, missing = list()) {
    structure(list(n_rows = nrow(values), n_covariates = 2L,
      covariate_names = c('category', 'numeric'), present_cols = c(2L, 1L),
      values = values[, c(2L, 1L), drop = FALSE], missing_rows_by_col = missing,
      experiment_index = experiment), class = c('cs_covariate_values_block', 'cs_covariate_values_compact'))
  }
  x <- structure(list(blocks = list(
    block(cbind(c(1, 1, 2, 99), c(10, 20, 30, 40)), 0L, list(`1` = 4L)),
    block(cbind(c(3, 2, 1), c(50, 60, 70)), 1L, list(`2` = 2L))),
    n_rows = 7L, n_covariates = 2L, covariate_names = c('category', 'numeric')),
    class = c('cs_covariate_values_blocks', 'cs_covariate_values_compact'))
  for (rows in list(1:7, c(7L, 1L, 4L, 5L), c(2L, 2L, 6L))) {
    args <- list(covariate_names = x$covariate_names, covariate_value_type = c(1L, 0L),
                 schema_encoding_version = 2L, default_experiment_index = 1L)
    dense <- do.call(sz$neural_build_covariate_distribution_profiles, c(list(
      X_mat = sz$cs2step_materialize_x_compact(x, rows),
      X_present_mat = sz$cs2step_materialize_x_present_compact(x, rows),
      experiment_index = c(rep(0L, 4), rep(1L, 3))[rows]), args))
    compact <- do.call(sz$cs2step_compact_covariate_profiles, c(list(x = x, rows = rows), args))
    expect_equal(compact$distribution_profiles, dense)
  }
})

test_that('schema versions are validated and preserved across runtime config and packing', {
  sz <- asNamespace('strategize')
  expect_identical(sz$neural_schema_encoding_version(), 1L)
  expect_identical(sz$neural_resolve_token_runtime_config(list(), list())$schema_encoding_version, 2L)
  expect_identical(sz$neural_resolve_token_runtime_config(list(), list(init_site_values = list()))$schema_encoding_version, 1L)
  expect_error(sz$neural_resolve_token_runtime_config(list(schema_encoding_version = 1L),
    list(schema_encoding_version = 2L)), 'disagree')
  expect_identical(sz$cs2step_neural_pack_model_info(list())$schema_encoding_version, 1L)
  for (v in c(1L, 2L)) {
    expect_identical(sz$cs2step_neural_pack_model_info(list(schema_encoding_version = v))$schema_encoding_version, v)
  }
  expect_error(sz$neural_schema_encoding_version(3), 'must be 1 or 2')
  expect_error(sz$neural_schema_encoding_version(c(1L, 2L)), 'must be 1 or 2')
})

test_that('nominal values without valid text have a code-independent fallback', {
  skip_if_no_jax()
  strategize:::initialize_jax()
  sz <- asNamespace('strategize'); env <- sz$strenv
  jnp <- function(x) env$jnp$array(x, dtype = env$dtj)
  info <- sz$neural_make_runtime_token_model_info(model_dims = 2L,
    covariate_names = 'party', covariate_name_text = matrix(0, 1, 2),
    covariate_value_type = 1L, schema_encoding_version = 2L,
    resp_cov_mean = 0, resp_cov_scale = 1, default_covariate_order = 0L,
    max_covariate_tokens = 1L, shared_projection_value_encoder = 'legacy_scalar')
  params <- neural_test_add_fused_covariate_value_params(list(
    W_covariate_value_shared = jnp(matrix(c(1, 2), 1)),
    W_covariate_name_text = jnp(diag(2)), W_covariate_value_text = jnp(diag(2)),
    E_covariate_missing = jnp(c(7, 9))), model_dims = 2L)
  tokens <- function(code, mi = info, present = 1) {
    result <- sz$neural_build_covariate_fused_tokens(mi, params, jnp(matrix(code, 1)),
      jnp(matrix(present, 1)), n_batch = 1L)
    as.array(env$np$array(result$tokens))
  }
  expect_equal(tokens(1), tokens(100))
  expect_equal(tokens(1), tokens(1e38))
  expect_false(isTRUE(all.equal(tokens(1), tokens(1, present = 0))))
  legacy <- info; legacy$schema_encoding_version <- NULL
  expect_false(isTRUE(all.equal(tokens(1, legacy), tokens(100, legacy))))
  info$covariate_value_text <- array(c(0, 5, 0, 7), c(1, 2, 2))
  info$covariate_value_text_present <- matrix(c(0, 1), 1)
  expect_equal(tokens(100), tokens(0))
  expect_equal(tokens(0.6), tokens(0))
  expect_false(isTRUE(all.equal(tokens(1), tokens(0))))
  # The same value at another code address gives the same token.
  moved <- info; moved$covariate_value_text <- array(0, c(1, 4, 2))
  moved$covariate_value_text[1, 4, ] <- c(5, 7)
  moved$covariate_value_text_present <- matrix(c(0, 0, 0, 1), 1)
  expect_equal(tokens(1), tokens(3, moved))
  expect_false(identical(sz$neural_model_jit_cache_key(info), sz$neural_model_jit_cache_key(legacy)))
})

test_that('request and checkpoint fingerprints distinguish schema versions', {
  sz <- asNamespace('strategize')
  fingerprint <- function(version) sz$cs2step_neural_outcome_request_fingerprint(
    Y = c(0, 1), W = matrix(c(1L, 2L), 2, 1),
    neural_token_info = if (is.null(version)) NULL else list(schema_encoding_version = version))
  expect_false(identical(fingerprint(1L)$hash, fingerprint(2L)$hash))
  predictor_fingerprint <- function(version = NULL) sz$cs2step_predictor_request_fingerprint(
    Y = c(0, 1), W = matrix(c(1L, 2L), 2, 1), model = 'neural', mode = 'single',
    neural_mcmc_control = if (is.null(version)) NULL else list(schema_encoding_version = version))
  expect_identical(predictor_fingerprint()$hash, predictor_fingerprint(2L)$hash)
  expect_false(identical(predictor_fingerprint(1L)$hash, predictor_fingerprint(2L)$hash))
  # A fresh request without token info still gets a version in its fingerprint.
  expect_true('schema' %in% fingerprint(NULL)$fields)
  versions <- lapply(c(1L, 2L), function(v) sz$neural_resolve_token_runtime_config(list(schema_encoding_version = v)))
  expect_false(identical(sz$neural_svi_checkpoint_fingerprint(list(token = versions[[1]]))$hash,
                         sz$neural_svi_checkpoint_fingerprint(list(token = versions[[2]]))$hash))
})
