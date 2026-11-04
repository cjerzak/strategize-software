# Version 1 is the input contract for saved models without an explicit version.
# Fresh fits opt into version 2 in neural_resolve_token_runtime_config(). Never
# infer a saved model's version from the installed package version.
neural_schema_encoding_version <- function(value = NULL) {
  version <- suppressWarnings(as.numeric(value %||% 1L))
  if (length(version) != 1L || is.na(version) || !version %in% c(1, 2)) {
    stop("'schema_encoding_version' must be 1 or 2.", call. = FALSE)
  }
  as.integer(version)
}

neural_training_schema_encoding_version <- function(token_info = NULL, control = NULL) {
  version <- neural_schema_encoding_version(
    token_info$schema_encoding_version %||% control$schema_encoding_version %||%
      if (is.null(control$init_site_values)) 2L else 1L
  )
  if (!is.null(control$schema_encoding_version) &&
      neural_schema_encoding_version(control$schema_encoding_version) != version) {
    stop("Token info and training control disagree on 'schema_encoding_version'.", call. = FALSE)
  }
  version
}

neural_covariate_value_types <- function(value, n_covariates) {
  if (is.null(value)) return(rep.int(0L, n_covariates))
  value <- suppressWarnings(as.numeric(value))
  if (length(value) != n_covariates || anyNA(value) ||
      any(!value %in% c(0, 1, 2))) {
    stop("'covariate_value_type' must contain one numeric (0), nominal (1), or ordered (2) type per covariate.",
         call. = FALSE)
  }
  as.integer(value)
}
