generate_ExactSol <- function(){

  JaxVectorScatterUpdate <- compile_fxn(function(tensor, updates, indices){
    # replaces  tf.tensor_scatter_nd_update
    tensor <- tensor$at[indices]$set(updates)
  })

  main_d_vec <- if (!is.null(main_info$d_adj) && length(main_info$d_adj) == nrow(main_info)) {
    main_info$d_adj
  } else {
    main_info$d
  }
  has_interactions <- !is.null(inter_indices_i0) &&
    as.integer(inter_indices_i0$size) > 0L &&
    !is.null(interaction_info) &&
    nrow(interaction_info) > 0L
  inter_d_vec <- if (has_interactions) {
    if (!is.null(interaction_info$d_adj)) interaction_info$d_adj else interaction_info$d
  } else {
    integer(0)
  }
  inter_dp_vec <- if (has_interactions) {
    if (!is.null(interaction_info$dp_adj)) interaction_info$dp_adj else interaction_info$dp
  } else {
    integer(0)
  }
  id_main_vec <- paste(main_d_vec, main_info$l, sep = "_")

  solve_exact_linear <- function(mat, rhs, out_dtype) {
    solve_dtype <- if (identical(out_dtype, strenv$jnp$float16)) {
      strenv$jnp$float32
    } else {
      out_dtype
    }
    mat_use <- mat$astype(solve_dtype)
    rhs_use <- strenv$jnp$reshape(rhs$astype(solve_dtype), list(-1L, 1L))
    strenv$jnp$linalg$solve(mat_use, rhs_use)$astype(out_dtype)
  }

  # ParameterizationType == "Implicit" solution
  if(strenv$ParameterizationType == "Implicit"){
    Neg4lambda_diag <- strenv$jnp$array(rep(-4 * lambda, times = n_main_params))
    Neg4lambda_update <- strenv$jnp$array(as.matrix(-4 * lambda), strenv$dtj)
    Neg2lambda_update <- strenv$jnp$array(as.matrix(-2 * lambda), strenv$dtj)
    Const_4_lambda_pl <- strenv$jnp$array(as.matrix(4 * lambda * p_vec_use), strenv$dtj)
    Const_2_lambda_plprime <- strenv$jnp$array(as.matrix(2 * lambda * p_vec_sum_prime_use), dtype = strenv$dtj)

    generate_ExactSolImplicit <- function(EST_COEFFICIENTS_tf){
      EST_COEFFICIENTS_tf <- strenv$jnp$reshape(EST_COEFFICIENTS_tf, list(-1L, 1L))
      main_coef <- strenv$jnp$take(EST_COEFFICIENTS_tf, indices = main_indices_i0, axis = 0L)
      inter_coef <- if (has_interactions) {
        strenv$jnp$take(EST_COEFFICIENTS_tf, indices = inter_indices_i0, axis = 0L)
      } else {
        NULL
      }
      b_vec <- strenv$jnp$subtract(
        strenv$jnp$subtract(strenv$jnp$negative(main_coef), Const_4_lambda_pl),
        Const_2_lambda_plprime
      )

      C_cols <- lapply(seq_len(n_main_params), function(main_comp){
        row_ <- strenv$jnp$zeros(list(n_main_params), dtype = strenv$dtj)

        # update diagonal component
        row_ <- JaxVectorScatterUpdate(
          row_,
          updates = strenv$jnp$reshape(Neg4lambda_update, list(1L, 1L)),
          indices = n2int(as.matrix(ai(main_comp - 1L)))
        )

        # update off-diagonal component (same d)
        same_d_idx <- setdiff(which(main_d_vec == main_d_vec[[main_comp]]), main_comp)
        if (length(same_d_idx) > 0L) {
          same_d_diff_l <- n2int(as.matrix(ai(same_d_idx - 1L)))
          SameDDiffL_update <- strenv$jnp$multiply(
            strenv$jnp$array(-2 * lambda, dtype = strenv$dtj),
            strenv$jnp$ones(list(as.integer(length(same_d_idx)), 1L), dtype = strenv$dtj)
          )
          row_ <- JaxVectorScatterUpdate(
            row_,
            updates = SameDDiffL_update,
            indices = same_d_diff_l
          )
        }

        # update off-diagonal component (different d)
        if (has_interactions) {
          d_cur <- main_d_vec[[main_comp]]
          l_cur <- main_info$l[[main_comp]]
          ind1 <- (inter_d_vec == d_cur & interaction_info$l == l_cur)
          ind2 <- (inter_dp_vec == d_cur & interaction_info$lp == l_cur)
          which_inter <- which(ind1 | ind2)
          if (length(which_inter) > 0L) {
            id_d <- paste(inter_d_vec[which_inter], interaction_info$l[which_inter], sep = "_")
            id_dp <- paste(inter_dp_vec[which_inter], interaction_info$lp[which_inter], sep = "_")
            id_ <- ifelse(inter_d_vec[which_inter] != d_cur, yes = id_d, no = id_dp)
            inter_into_main <- match(id_, id_main_vec)
            inter_coef_ <- strenv$jnp$reshape(
              strenv$jnp$take(inter_coef, indices = n2int(ai(which_inter - 1L)), axis = 0L),
              list(as.integer(length(which_inter)), 1L)
            )
            row_ <- JaxVectorScatterUpdate(
              row_,
              updates = inter_coef_,
              indices = n2int(as.matrix(ai(inter_into_main - 1L)))
            )
          }
        }
        return(strenv$jnp$expand_dims(row_, 1L))
      })
      C_mat <- strenv$jnp$transpose(strenv$jnp$concatenate(C_cols, 1L))

      return(pi_star <- solve_exact_linear(C_mat, b_vec, EST_COEFFICIENTS_tf$dtype))
    }
    getPiStar_exact <- generate_ExactSolImplicit
  }

  # ParameterizationType == "Full" equality-constrained KKT solution
  if(strenv$ParameterizationType == "Full"){
    Const_2_lambda_pl <- strenv$jnp$array(as.matrix(2 * lambda * p_vec_use), strenv$dtj)
    Const_2_lambda_plprime <- strenv$jnp$array(as.matrix(2 * lambda * p_vec_sum_prime_use), strenv$dtj)
    Neg4lambda_update <- strenv$jnp$array(as.matrix(-4 * lambda), strenv$dtj)
    Neg2lambda_update <- strenv$jnp$array(as.matrix(-2 * lambda), strenv$dtj)
    unique_factors_full <- unique(main_d_vec)
    n_factors_full <- length(unique_factors_full)
    A_num_full <- do.call(rbind, lapply(unique_factors_full, function(d_val) {
      as.numeric(main_d_vec == d_val)
    }))
    A_jnp_full <- strenv$jnp$array(A_num_full, dtype = strenv$dtj)
    Zero_dd_full <- strenv$jnp$zeros(
      list(as.integer(n_factors_full), as.integer(n_factors_full)),
      dtype = strenv$dtj
    )
    Ones_d_full <- strenv$jnp$ones(list(as.integer(n_factors_full), 1L), dtype = strenv$dtj)

    generate_ExactSolExplicit <- function(EST_COEFFICIENTS_tf){
      EST_COEFFICIENTS_tf <- strenv$jnp$reshape(EST_COEFFICIENTS_tf, list(-1L, 1L))
      main_coef <- strenv$jnp$take(EST_COEFFICIENTS_tf, indices = main_indices_i0, axis = 0L)
      inter_coef <- if (has_interactions) {
        strenv$jnp$take(EST_COEFFICIENTS_tf, indices = inter_indices_i0, axis = 0L)
      } else {
        NULL
      }
      b_vec <- strenv$jnp$subtract(strenv$jnp$negative(main_coef), Const_2_lambda_pl)

      H_cols <- lapply(seq_len(n_main_params), function(main_comp){
        row_ <- strenv$jnp$zeros(list(n_main_params), dtype = strenv$dtj)

        # update diagonal component (-2 * lambda * I)
        row_ <- JaxVectorScatterUpdate(
          row_,
          updates = strenv$jnp$reshape(Neg2lambda_update, list(1L, 1L)),
          indices = n2int(as.matrix(ai(main_comp - 1L)))
        )

        # update off-diagonal cross-factor interaction component (Gamma)
        if (has_interactions) {
          d_cur <- main_d_vec[[main_comp]]
          l_cur <- main_info$l[[main_comp]]
          ind1 <- (inter_d_vec == d_cur & interaction_info$l == l_cur)
          ind2 <- (inter_dp_vec == d_cur & interaction_info$lp == l_cur)
          which_inter <- which(ind1 | ind2)
          if (length(which_inter) > 0L) {
            id_d <- paste(inter_d_vec[which_inter], interaction_info$l[which_inter], sep = "_")
            id_dp <- paste(inter_dp_vec[which_inter], interaction_info$lp[which_inter], sep = "_")
            id_ <- ifelse(inter_d_vec[which_inter] != d_cur, yes = id_d, no = id_dp)
            inter_into_main <- match(id_, id_main_vec)
            inter_coef_ <- strenv$jnp$reshape(
              strenv$jnp$take(inter_coef, indices = n2int(ai(which_inter - 1L)), axis = 0L),
              list(as.integer(length(which_inter)), 1L)
            )
            row_ <- JaxVectorScatterUpdate(
              row_,
              updates = inter_coef_,
              indices = n2int(as.matrix(ai(inter_into_main - 1L)))
            )
          }
        }
        return(strenv$jnp$expand_dims(row_, 1L))
      })
      H_mat <- strenv$jnp$transpose(strenv$jnp$concatenate(H_cols, 1L))
      top_blk <- strenv$jnp$concatenate(list(H_mat, strenv$jnp$transpose(A_jnp_full)), axis = 1L)
      bot_blk <- strenv$jnp$concatenate(list(A_jnp_full, Zero_dd_full), axis = 1L)
      KKT_mat <- strenv$jnp$concatenate(list(top_blk, bot_blk), axis = 0L)
      rhs_kkt <- strenv$jnp$concatenate(list(b_vec, Ones_d_full), axis = 0L)
      sol_kkt <- solve_exact_linear(KKT_mat, rhs_kkt, EST_COEFFICIENTS_tf$dtype)

      return(pi_star <- strenv$jnp$take(
        sol_kkt,
        strenv$jnp$arange(as.integer(n_main_params)),
        axis = 0L
      ))
    }
    getPiStar_exact <- generate_ExactSolExplicit
  }
}
