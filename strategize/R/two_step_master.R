#' Estimate Optimal (or Adversarial) Stochastic Interventions for Conjoint Experiments
#'
#' @description
#' \code{strategize} implements the core methods described in the accompanying paper
#' for learning an optimal or adversarial probability distribution over conjoint factor levels.
#' It is specifically designed for forced-choice conjoint settings (e.g., candidate-choice experiments)
#' and can accommodate scenarios in which a single agent optimizes its strategy in isolation,
#' or in which two (potentially adversarial) agents simultaneously optimize against each other.
#'
#' This function can be used to find the \emph{optimal stochastic intervention} for maximizing
#' an outcome of interest (e.g., vote choice, rating, or utility), possibly subject to a penalty
#' that keeps the learned distribution close to the original design distribution. It can also
#' incorporate institutional rules (e.g., primaries, multiple stages of choice) by specifying
#' additional arguments. Estimation can be done under standard generalized linear modeling assumptions
#' or more advanced approaches. The function returns estimates of the learned distribution and
#' the associated performance quantity (\eqn{Q(\boldsymbol{\pi}^\ast)}) along with optional inference based on
#' the (asymptotic) delta method.
#'
#' @param Y A numeric or binary vector of observed outcomes, typically in \code{\{0,1\}} for forced-choice
#'   conjoint tasks, indicating whether the profile was selected. For instance, \code{Y = 1} if
#'   candidate A was chosen over candidate B, and \code{Y = 0} otherwise. The length must match
#'   the number of rows in \code{W}.
#'
#' @param W A matrix or data frame representing the assigned levels of each factor in a conjoint
#'   design (one column per factor). Each row corresponds to a single profile. For forced-choice
#'   tasks, a given respondent may have contributed multiple rows if you reshape pairwise choices
#'   into long format. If the experiment used multiple factors \eqn{D}, with each factor having
#'   \eqn{L_d} levels, \code{W} should capture all factor assignments accordingly.
#'
#' @param X An optional matrix or data frame of additional covariates, often respondent-level
#'   features (e.g., respondent demographics). If \code{K > 1}, \code{X} may be used internally to
#'   fit multi-cluster or multi-component outcome models, or to allow cluster-specific effect
#'   estimation for more granular insights. Defaults to \code{NULL}.
#'
#' @param lambda A numeric scalar or vector giving the regularization penalty (e.g., in Kullback-Leibler
#'   or L2 sense) used to shrink the learned probability distribution(s) of factor levels toward a
#'   baseline distribution \code{p_list}. Typically set via either domain knowledge or cross-validation.
#'
#' @param varcov_cluster_variable An optional vector of cluster identifiers (e.g., respondent IDs)
#'   used to form a robust variance-covariance estimate of the outcome model. If \code{NULL},
#'   the usual IID assumption is made. Defaults to \code{NULL}.
#'
#' @param competing_group_variable_respondent Optional variable marking competition group
#'   membership of respondents. Particularly relevant in adversarial settings
#'   (\code{adversarial = TRUE}) or multi-stage electoral settings, e.g., capturing the party of each
#'   respondent. Defaults to \code{NULL}.
#'
#' @param competing_group_variable_candidate Optional variable marking competition group
#'   membership of candidate profiles. Defaults to \code{NULL}.
#'
#' @param competing_group_competition_variable_candidate Optional variable indicating whether
#'   a candidate profile belongs to the competing group in adversarial settings. Defaults to \code{NULL}.
#'
#' @param competing_group_variable_respondent_proportions Optional numeric vector specifying
#'   the population proportions of each competing group. If \code{NULL}, proportions are estimated
#'   from the data. Useful when the sample proportions differ from the target population proportions.
#'   Defaults to \code{NULL}.
#'
#' @param pair_id A factor or numeric vector identifying the forced-choice pair. If each row of
#'   \code{W} is a single profile, \code{pair_id} groups the rows belonging to the same choice set.
#'   Defaults to \code{NULL}.
#'
#' @param respondent_id,respondent_task_id Another set of optional identifiers. \code{respondent_id}
#'   marks each respondent across tasks, while \code{respondent_task_id} can define unique IDs for
#'   repeated measurements from the same respondent across multiple tasks. Useful for advanced
#'   clustering or robust SEs. Defaults to \code{NULL}.
#'
#' @param profile_order If each forced-choice is shown with different ordering (e.g., `Candidate A`
#'   vs. `Candidate B`), \code{profile_order} can label each row accordingly. Helpful for ensuring
#'   consistent labeling of reference vs. opposing profiles. Defaults to \code{NULL}.
#'
#' @param p_list An optional list describing the baseline probability distribution over factor levels
#'   in \code{W}. Typically derived from the initial design distribution or uniform assignment
#'   distribution. If \code{NULL}, the function may assume uniform or attempt to estimate the
#'   distribution from \code{W}.
#'
#' @param slate_list An optional list (or lists) providing custom slates of candidate features
#'   (and their associated probabilities). Used in more advanced or adversarial setups where
#'   certain combinations must be included or excluded. If \code{NULL}, no special constraints
#'   beyond the usual factor-level distributions are applied.
#'
#' @param K Integer specifying the number of latent clusters for multi-component outcome models. If
#'   \code{K = 1}, no latent clustering is done. Defaults to \code{1}.
#'
#' @param nSGD Integer specifying the number of stochastic gradient descent (or gradient-based)
#'   iterations to use when learning the optimal distributions. Defaults to \code{100}.
#'
#' @param diff Logical indicating whether the outcome \code{Y} represents a first-difference or
#'   difference-based metric. In forced-choice contexts, typically \code{diff = FALSE}. Defaults
#'   to \code{FALSE}.
#'
#' @param adversarial Logical controlling whether to enable the max-min adversarial scenario. When
#'   \code{TRUE}, the function searches for a pair of distributions (one for each competing party
#'   or group) such that each party's distribution is optimal given the other party's distribution.
#'   Defaults to \code{FALSE}.
#'
#' @param adversarial_model_strategy Character string indicating whether to estimate
#'   \code{"four"} outcome models (primary + general for each group), \code{"two"} outcome models
#'   (one per group reused for both primary and general), or \code{"neural"} (Bayesian Transformer
#'   models with party tokens; defaults to a single pooled model across groups and stages. Set
#'   \code{neural_mcmc_control$n_bayesian_models = 2} to fit separate AST/DAG models). Defaults to
#'   \code{"four"}.
#'
#' @param include_stage_interactions Logical indicating whether to include stage (primary vs
#'   general) indicator and stage-by-factor interactions in the outcome model. When \code{NULL}
#'   (default), automatically set to \code{TRUE} when \code{adversarial_model_strategy = "two"}
#'   and \code{FALSE} otherwise. Including stage interactions allows a single pooled model to
#'   learn different response patterns for primary vs general election scenarios, which helps
#'   prevent pattern-matching equilibria where both parties converge to identical strategies.
#'
#' @param partial_pooling Logical indicating whether to partially pool (shrink) group-specific
#'   outcome model coefficients toward a shared average when
#'   \code{adversarial_model_strategy = "two"}. When \code{NULL} (default), automatically set to
#'   \code{TRUE} for the two-strategy adversarial case and \code{FALSE} otherwise.
#'
#' @param partial_pooling_strength Numeric scalar controlling the amount of shrinkage used for
#'   partial pooling in the two-strategy adversarial case. Interpreted as a pseudo-sample size:
#'   larger values increase pooling, smaller values preserve group differentiation. Defaults to
#'   \code{50}.
#'
#' @param use_regularization Logical indicating whether to regularize the outcome model (in addition
#'   to any penalty \code{lambda} on the distribution shift). This can help avoid overfitting in
#'   high-dimensional designs. Defaults to \code{TRUE}.
#'
#' @param force_gaussian Logical indicating whether to force a Gaussian-based outcome modeling
#'   approach, even if \code{Y} is binary or forced-choice. If \code{FALSE}, the function attempts
#'   to choose a more appropriate link (e.g., \code{"binomial"}). Defaults to \code{FALSE}.
#'
#' @param force_reinforce Logical indicating whether to force REINFORCE-based optimization for
#'   the neural average-case objective when exact small-support enumeration is available. This only
#'   affects the optimization objective path; reported \code{Q} values continue to use the existing
#'   exact report-time evaluation when available. Defaults to \code{FALSE}.
#'
#' @param a_init_sd Numeric scalar specifying the standard deviation for random initialization
#'   of unconstrained parameters used in the gradient-based search over factor-level probabilities.
#'   Defaults to \code{0.001}.
#'
#' @param outcome_model_type Character string specifying the outcome model to use. Currently
#'   supports \code{"glm"} for generalized linear models or \code{"neural"} for a neural-network
#'   approximation. Defaults to \code{"glm"}.
#'
#' @param neural_mcmc_control Optional list overriding default MCMC settings used when
#'   \code{outcome_model_type = "neural"}. Named entries override the defaults in
#'   \code{two_step_model_outcome_neural.R}.
#'   \code{transformer_ffn = "auto"} enables transformer MoE for SVI and dense
#'   SwiGLU for full MCMC. Select \code{"swiglu"} to use dense layers with SVI.
#'   The \code{transformer_moe} list defaults to eight routed experts,
#'   top-2 routing, one shared expert, expert width \code{ModelDims}, and one
#'   dense prefix layer (zero when \code{ModelDepth = 1}). Its controls are
#'   \code{n_routed_experts}, \code{n_experts_per_tok}, \code{n_shared_experts},
#'   \code{moe_d_ff}, \code{first_k_dense}, \code{routed_scaling_factor}
#'   (default 1), \code{capacity_factor} (1.5), and \code{router_bias_rate}
#'   (0.001). Capacity limits apply during training over valid global tokens;
#'   prediction uses exact selected experts with frozen router biases. Saved
#'   models retain their architecture during adaptation. Set
#'   \code{neural_mcmc_control$uncertainty_scope = "output"} to compute delta-method
#'   uncertainty using only the output-layer parameters (default is \code{"all"}), or
#'   \code{"none"} for a pure maximum-likelihood fit with no posterior (requires
#'   \code{compute_se = FALSE}). \code{neural_mcmc_control$residual_gate_init} sets the
#'   initial trunk residual gate and \code{neural_mcmc_control$output_proj_init =
#'   "depth_scaled"} starts the residual-writing projections at
#'   \eqn{1/\sqrt{2 \cdot depth}} of their regular init sd.
#'   \code{neural_mcmc_control$svi_weight_decay} (default 0) applies decoupled
#'   weight decay to the Muon hidden matrices as \eqn{lr(t) \cdot decay \cdot p}; with
#'   \code{svi_weight_decay_batch_scaling = TRUE} (the default) it also takes the
#'   \code{svi_lr_batch_scaling} factor. In adversarial
#'   neural mode, set \code{neural_mcmc_control$n_bayesian_models = 2} to fit separate AST/DAG
#'   models (default is 1 for a single differential model). Use
#'   \code{neural_mcmc_control$ModelDims} and \code{neural_mcmc_control$ModelDepth} to override
#'   the Transformer hidden width and depth. Pairwise neural fits default to
#'   \code{neural_mcmc_control$cross_candidate_encoder = "term"} when unspecified,
#'   except rank-positive low-rank respondent-candidate interaction defaults to
#'   \code{"none"} to avoid duplicating pairwise interaction capacity. Set
#'   \code{neural_mcmc_control$cross_candidate_encoder = "term"} (or \code{TRUE}) to include
#'   the opponent-dependent cross-candidate term in pairwise mode, set
#'   \code{neural_mcmc_control$cross_candidate_encoder = "attn"} to add a lightweight
#'   cross-attention step. When combined with
#'   \code{neural_mcmc_control$residual_mode = "full_attn"}, that step consumes the
#'   depth-attended candidate-token readout. Set
#'   \code{neural_mcmc_control$cross_candidate_encoder = "full"}
#'   to enable a full cross-encoder that jointly encodes both candidates. Use
#'   \code{"none"} (or \code{FALSE}) to disable. Set
#'   \code{neural_mcmc_control$qk_norm = TRUE} (default) to apply RMSNorm to projected
#'   queries and keys before forming attention logits. Set
#'   \code{neural_mcmc_control$residual_mode = "full_attn"} to replace the
#'   default additive/ReZero residual path with full depth-wise attention over
#'   all prior layer outputs plus a final depth-attentive readout; use
#'   \code{"standard"} (default) to keep the
#'   existing residual formulation. Rank-positive low-rank Bernoulli pairwise
#'   logits use RMS logit normalization by default; set
#'   \code{neural_mcmc_control$low_rank_logit_normalization = "none"} to
#'   disable it. Explicit \code{low_rank_logit_transform = "softclip"} remains
#'   supported for compatibility. When additive utility is enabled, its output
#'   head uses RMS normalization by default; set
#'   \code{neural_mcmc_control$additive_utility_normalization = "none"} to
#'   restore the raw additive head.
#'   For variational inference (subsample_method = "batch_vi"), set
#'   \code{neural_mcmc_control$optimizer} to \code{"muon"} (default; requires \code{optax.contrib.muon} and \code{MuonDimensionNumbers}),
#'   \code{"adam"} (numpyro.optim), \code{"adamw"} (AdamW), or \code{"adabelief"} (optax).
#'   Muon is only applied to matrix-valued model-weight locations when the guide preserves
#'   matrix structure. Incompatible dependencies or \code{vi_guide = "auto_diagonal"}
#'   cause an error; select another optimizer explicitly to use that guide.
#'   Learning-rate decay is controlled by
#'   \code{neural_mcmc_control$svi_steps} (integer steps, or \code{"optimal"} for
#'   a heuristic targeting 20 non-padding encoder token positions per stored model
#'   parameter, using the resolved architecture and global training batch). Shared
#'   recurrent weights count once; active MoE parameters and recurrent layer passes
#'   are reported separately in \code{svi_budget_info$accounting}. Token exposure is
#'   measured before schema dropout and excludes validation rows. This is not a
#'   validated compute optimum. Explicit budgets and compatible checkpoint resumes
#'   retain their step counts. The schedule is selected with
#'   \code{neural_mcmc_control$svi_lr_schedule} (default \code{"warmup_cosine"}), with optional
#'   \code{svi_lr_warmup_frac} and \code{svi_lr_end_factor}. Validation-based
#'   early stopping is enabled by default for SVI-backed neural fits; set
#'   \code{neural_mcmc_control$early_stopping = FALSE} to force the full
#'   \code{svi_steps} budget. Use
#'   \code{neural_mcmc_control$early_stopping_n_checks} (default \code{10}) to
#'   request an approximate number of validation checks during SVI early
#'   stopping; the cadence is derived as
#'   \code{ceiling(svi_steps / early_stopping_n_checks)}. Use
#'   \code{neural_mcmc_control$early_stopping_patience} (default \code{3}) to
#'   control how many consecutive non-improving validation checks are tolerated
#'   before stopping, including compact streaming SVI. Set
#'   \code{neural_mcmc_control$early_stopping_validation_frac} (default \code{0.05})
#'   to retain approximately that fraction of evaluable observations in the
#'   held-out validation split, and optionally
#'   \code{neural_mcmc_control$early_stopping_validation_max_n} (default
#'   \code{2048}) to cap the retained validation size after fraction-based
#'   sizing. Set \code{early_stopping_validation_max_n = NULL} to disable that
#'   cap. Validation retains whole respondent clusters, so its size can exceed
#'   the requested cap by at most one cluster. By default,
#'   \code{svi_objective_normalization = "per_observation"} scales the complete
#'   ELBO gradient by the reciprocal observation count before global-norm
#'   clipping. The likelihood-to-KL ratio and reported ELBO are unchanged. Use
#'   \code{"none"} for the former summed-gradient convention. Optimizer
#'   diagnostics record actual clipping counts and update-to-parameter ratios.
#'   Checkpoint gradient diagnostics are enabled by default for SVI fits
#'   and are evaluated at the early-stopping checkpoint cadence; set
#'   \code{neural_mcmc_control$gradient_diagnostics = FALSE} to disable them.
#'   Set \code{neural_mcmc_control$seed} (default \code{123}) to make SVI,
#'   posterior sampling, and MCMC JAX PRNG streams reproducible.
#'   Advanced restart checkpoints can be enabled with
#'   \code{neural_mcmc_control$checkpoint_path}; rerunning with the same data and
#'   controls resumes from \code{latest.rds} and promotes the best validation
#'   checkpoint when present. \code{checkpoint_resume} defaults to \code{TRUE}
#'   when a checkpoint path is present, \code{checkpoint_n_checks} defaults to
#'   \code{10} for non-early-stopping checkpoint cadence, and
#'   \code{checkpoint_compress} defaults to \code{FALSE}.
#'
#' @param penalty_type A character string specifying the type of penalty (e.g., \code{"KL"}, \code{"L2"},
#'   or \code{"LogMaxProb"}) used in the objective function for shifting the factor-level probabilities
#'   away from the baseline \code{p_list}. Defaults to \code{"KL"}.
#'
#' @param compute_se Logical indicating whether standard errors should be computed for the final
#'   estimates (via the delta method or related expansions). Defaults to \code{FALSE}.
#'
#' @param policy_control Optional execution controls. \code{loop = "auto"}
#'   uses a compiled scan for GLMs and the R loop for neural outcomes;
#'   \code{"r"} selects the reference loop. \code{trace = FALSE} omits full
#'   per-iteration policy snapshots. \code{remat = TRUE} checkpoints scan steps
#'   during full-trace differentiation. \code{se_chunk_size = 16L} bounds the
#'   number of Jacobian output rows differentiated together. In
#'   \code{cv_strategize()}, \code{reuse_outcomes = TRUE} reuses fitted GLMs
#'   within each fold across penalties. These controls preserve the objective.
#' @param se_method Character string specifying the SE computation method when \code{compute_se = TRUE}.
#'   \code{"full"} differentiates through the full optimization trace (default). \code{"implicit"}
#'   uses implicit differentiation at the solution (adversarial equilibrium or non-adversarial optimum).
#'
#' @param conda_env A character string naming a Python conda environment that includes \pkg{jax},
#'   \pkg{optax}, and other dependencies used by the optimization workflow. If not \code{NULL},
#'   the function attempts to activate that environment. Defaults to \code{"strategize_env"}.
#'
#' @param conda_env_required Logical; if \code{TRUE}, raises an error if the environment given by
#'   \code{conda_env} cannot be activated. Otherwise, the function attempts to proceed with any
#'   available installation. Defaults to \code{FALSE}.
#'
#' @param conf_level Numeric in \eqn{(0,1)}, specifying the confidence level for intervals or
#'   credible bounds. Defaults to \code{0.90}.
#'
#' @param nFolds_glm Integer specifying the number of folds (default \code{3L}) for internal
#'   cross-validation used in certain outcome model or regularization steps. Defaults to \code{3L}.
#'
#' @param folds An optional user-supplied partitioning or CV scheme, overriding \code{nFolds_glm}.
#'   Defaults to \code{NULL}.
#'
#' @param crossfit_q Logical. If \code{TRUE}, compute a cross-fitted policy-value
#'   diagnostic for supported pairwise forced-choice binomial GLM runs. This currently
#'   includes non-adversarial average-case runs and adversarial
#'   \code{adversarial_model_strategy = "four"} runs with exactly two respondent
#'   and candidate groups. The returned
#'   fields \code{Q_crossfit}, \code{Q_reference_crossfit}, and
#'   \code{Q_gain_crossfit} summarize out-of-fold value for the learned policy
#'   relative to the assignment-policy baseline.
#'
#' @param crossfit_q_control Optional list controlling cross-fitted Q evaluation.
#'   Supports \code{folds}, \code{seed}, \code{split_by}, \code{estimators},
#'   \code{headline}, \code{weight_clip}, \code{n_policy_draws},
#'   \code{chunk_size}, \code{return_fold_results}, and \code{perspective_group}.
#'   The default headline is \code{"dr_hajek"}; ordinary DR, IPS, SNIPS and
#'   model-only values remain diagnostics. For average-case \code{K = 1},
#'   \code{adaptive_lambda = TRUE} selects the smallest feasible penalty in
#'   \code{lambda_path} separately inside each training fold. Feasibility uses
#'   \code{design_ess_fraction_min}, \code{design_abs_ess_min}, and
#'   \code{design_max_weight}, without heldout outcomes. The selected policy
#'   and every attempted penalty retain diagnostics; failure of the entire path
#'   is explicitly recorded. \code{policy_benchmark = TRUE} evaluates marginal
#'   probability recipes from the same fold models using \code{amce_tau_grid}.
#'   Saved contributions include respondent IDs, policy weights, and predictions.
#'   Use \code{split_by = "respondent_id"} to keep repeated tasks together.
#'   Adversarial selection of \code{perspective_group} defaults to the first
#'   sorted label; independent group-specific assignment under \code{p_list}
#'   is assumed. Adaptive selection and marginal benchmarks require average-case
#'   \code{K = 1}; other supported crossfit modes retain their fixed-penalty path.
#'
#' @param nMonte_adversarial Integer specifying the number of Monte Carlo samples used in adversarial
#'   or max-min steps, e.g., sampling from the opposing candidate's distribution to approximate
#'   expected payoffs. Defaults to \code{5L}.
#'
#' @param primary_pushforward Character string controlling the primary-stage push-forward estimator.
#'   Use \code{"mc"} (default) for Monte Carlo sampling with per-draw primary winners, or
#'   \code{"linearized"} for the faster averaged-weight approximation, or
#'   \code{"multi"} for multi-candidate primaries.
#' @param primary_strength Numeric scalar controlling primary decisiveness. Values > 1 make
#'   primary outcomes more deterministic; values in (0, 1) make primaries more noisy. Defaults
#'   to 1.0 (neutral scaling).
#' @param primary_n_entrants Integer number of entrant candidates sampled per party in
#'   multi-candidate primaries (\code{primary_pushforward = "multi"}). Defaults to 1.
#' @param primary_n_field Integer number of field candidates sampled per party in
#'   multi-candidate primaries (\code{primary_pushforward = "multi"}). Defaults to 1.
#' 
#' @param nMonte_Qglm Integer specifying the number of Monte Carlo samples for evaluating or
#'   approximating the quantity of interest under certain outcomes or distributions. Defaults to
#'   \code{100L}.
#'
#' @param learning_rate_max Base learning rate for gradient-based optimizers. Defaults to
#'   \code{0.001}.
#'
#' @param temperature Numeric temperature parameter used in Gumbel-Softmax sampling to smooth
#'   the exploration of the probability simplex. Smaller values yield distributions closer to the
#'   argmax. Defaults to \code{0.5}.
#'
#' @param save_outcome_model Logical indicating whether to save the fitted outcome model to
#'   disk for reuse. Useful for large models or repeated runs. Defaults to \code{FALSE}.
#'
#' @param presaved_outcome_model Logical indicating whether to use a previously saved outcome
#'   model instead of re-fitting. Defaults to \code{FALSE}.
#'
#' @param outcome_model_key Optional character string to append to saved outcome model
#'   filenames. Useful for distinguishing between different model configurations or
#'   experimental runs. When provided, files are saved as
#'   \code{main_{group}_{round}_{key}.csv}. Defaults to \code{NULL}.
#'
#' @param use_optax Logical indicating whether to use the \href{https://github.com/google-deepmind/optax}{\code{optax}}
#'   library for gradient-based optimization in JAX (\code{TRUE}) or a built-in method (\code{FALSE}).
#'   Defaults to \code{FALSE}.
#'
#' @param optim_type A character string for choosing which optimizer or approach is used internally
#'   (e.g., \code{"gd"} for gradient descent). Defaults to \code{"gd"}.
#' @param optimism Character string controlling optimistic / extra-gradient updates for the gradient
#'   optimizer. Options: \code{"extragrad"} (default; classic Korpelevich extra-gradient),
#'   \code{"smp"} (stochastic mirror-prox: extra-gradient with weighted averaging of look-ahead points),
#'   \code{"ogda"} (optimistic gradient), \code{"rain"} (RAIN: Recursive Anchored Iteration with
#'   anchored extra-gradient and increasing quadratic anchor penalties), or \code{"none"}
#'   (standard updates). Only supported when
#'   \code{use_optax = FALSE}.
#' @param optimism_coef Numeric scalar controlling the magnitude of optimism adjustments. For
#'   \code{"ogda"}, this scales the optimistic correction term. Ignored when
#'   \code{optimism = "rain"}.
#' @param rain_lambda Numeric scalar giving the base RAIN regularization scale \eqn{\lambda}.
#'   The staged algorithm uses \eqn{\lambda_0 = \gamma \lambda} and grows by
#'   \eqn{(1+\gamma)} each stage. Only used when \code{optimism = "rain"}.
#' @param rain_gamma Non-negative numeric scalar for the RAIN anchor-growth parameter \eqn{\gamma}.
#'   Larger values grow anchor weights faster. If not supplied, the default is
#'   auto-scaled downward when \code{nSGD} exceeds 100 to keep total anchor growth
#'   roughly constant. Only used when \code{optimism = "rain"}.
#' @param rain_L Optional numeric scalar for the Lipschitz constant \eqn{L} used by RAIN.
#'   When supplied and \code{rain_eta} is missing, \code{rain_eta} defaults to
#'   \eqn{1/(8L)} and stage lengths follow \eqn{T_s = 16L/\lambda_s}. If \code{NULL},
#'   \eqn{L} is estimated from \code{rain_eta}. Only used when \code{optimism = "rain"}.
#' @param rain_eta Optional numeric scalar step size \eqn{\eta} for RAIN. Defaults to
#'   \code{0.001} and is auto-scaled downward when \code{nSGD} exceeds 100 if not
#'   supplied. If \code{rain_L} is supplied and \code{rain_eta} is missing, defaults
#'   to \eqn{1/(8L)}. Only used when \code{optimism = "rain"}.
#' @param rain_variant Character string specifying the RAIN variant. Options:
#'   \code{"alg10_staged"} (merged Algorithm 10 with recursive stage anchors; default) or
#'   \code{"alg9_single_loop"} (single-loop variant; not yet implemented). Only used when
#'   \code{optimism = "rain"}.
#' @param rain_output Character string controlling the stage output for RAIN.
#'   \code{"uniform_half"} samples uniformly from half-iterates within the stage (most faithful);
#'   \code{"last"} returns the last iterate (default). Only used when \code{optimism = "rain"}.
#' @param compute_hessian Logical. Whether to compute Hessian functions for equilibrium
#'   geometry analysis in adversarial mode. When \code{TRUE} (default), Hessian functions
#'   are JIT-compiled to enable \code{\link{check_hessian_geometry}} analysis. Set to
#'   \code{FALSE} to skip Hessian computation for faster execution.
#' @param hessian_max_dim Integer. Maximum number of parameters per player before
#'   automatically skipping Hessian computation. Defaults to \code{50L}. For problems
#'   with more parameters, Hessian computation is skipped to avoid memory/time overhead.
#'   The result will have \code{hessian_skipped_reason = "high_dimension"} in this case.
#'
#' @return A named \code{list} containing:
#' \describe{
#' \item{\code{pi_star_point}}{An estimate of the (possibly multi-cluster or adversarial)
#' optimal distribution(s) over the factor levels.
#'
#' Structure depends on parameters:
#' - If \code{adversarial = TRUE} and \code{K = 1}, returns a pair of distributions (e.g., maximin solutions).
#' - If \code{K > 1}, returns a list where each element corresponds to a cluster-optimal distribution.
#' - Otherwise, returns a single distribution.}
#'
#' \item{\code{pi_star_se}}{Standard errors for entries in \code{pi_star_point}. Mirrors the structure of \code{pi_star_point} (e.g., a pair of SEs if \code{adversarial = TRUE} and \code{K = 1}). Only present if \code{compute_se = TRUE}.}
#'
#' \item{\code{Q_point}}{Primary point estimate(s) of the optimized outcome (e.g., utility or vote share). Matches the structure of \code{pi_star_point}.}
#'
#' \item{\code{Q_se}}{Primary standard errors for \code{Q_point}. Only present if \code{compute_se = TRUE}.}
#'
#' \item{\code{Q_point_mEst}, \code{Q_se_mEst}}{Backward-compatible aliases for \code{Q_point} and \code{Q_se}.}
#'
#' \item{\code{Q_point_in_sample}}{In-sample point estimate of the Q objective at the
#' optimized policy. Identical to \code{Q_point}; provided under an unambiguous name.}
#'
#' \item{\code{Q_reference_in_sample}}{The same in-sample Q objective evaluated at the
#' reference (randomization) distribution \code{p_list} (both players at \code{p_list}
#' in adversarial/difference modes), using the same report-phase estimator as
#' \code{Q_point_in_sample}. \code{NA_real_} if the evaluation fails.}
#'
#' \item{\code{Q_gain_in_sample}}{\code{Q_point_in_sample - Q_reference_in_sample}.
#' Comparing with \code{Q_gain_crossfit} (in-sample minus cross-fitted gain) estimates
#' the optimism of the in-sample gain.}
#'
#' \item{\code{pi_star_lb}, \code{pi_star_ub}}{Confidence bounds for \code{pi_star_point} (if \code{compute_se = TRUE} and a confidence level is provided).}
#'
#' \item{\code{outcome_model_view}}{Interpretable summaries of the fitted outcome models (by player and stage).
#' Includes main-effect tables and top interactions for AST/DAG primary/general submodels when available.}
#'
#' \item{\code{CVInfo}}{Cross-validation performance data (if applicable). Typically a \code{data.frame} or list.}
#'
#' \item{\code{Q_crossfit}, \code{Q_reference_crossfit}, \code{Q_gain_crossfit}}{Optional
#' cross-fitted policy-value diagnostics returned when \code{crossfit_q = TRUE}.}
#'
#' \item{\code{Q_crossfit_info}}{Optional fold-level and estimator-level diagnostics
#' for cross-fitted Q evaluation, including IPS/SNIPS/model/DR summaries and
#' importance-weight effective sample size. For adversarial runs this also records
#' the perspective/opponent groups, target and reference summaries, and the
#' independent-product assignment assumption used for profile weights.}
#'
#' \item{\code{estimationType}}{String indicating the approach used by the active estimator, \code{"TwoStep"}.}
#'
#' \item{\code{...}}{Additional internal details (e.g., fitted models, optimization logs).}
#' }
#'
#' @details
#' \strong{Modeling the outcome:} Internally, \code{strategize} may fit a generalized linear model
#' or a more flexible approach (such as multi-cluster factorization) to learn the mapping from
#' factor-level assignments \code{W} (and optional covariates \code{X}) onto outcomes \code{Y}.
#' Once these outcome coefficients are estimated, the function uses gradient-based or closed-form
#' solutions to find the \emph{optimal stochastic intervention(s)}, i.e., new factor-level probability
#' distributions that maximize an expected outcome (or solve the max-min adversarial problem).
#'
#' \strong{Adversarial or strategic design:} When \code{adversarial = TRUE}, the function attempts to
#' solve a zero-sum game in which one agent (say, \dQuote{A}) chooses its distribution to maximize
#' vote share, while the other (\dQuote{B}) simultaneously chooses its distribution to minimize
#' \dQuote{A}'s vote share. In many settings, \code{competing_group_variable_respondent} and related
#' arguments help define which respondents belong to the \dQuote{A} or \dQuote{B} sub-electorate
#' (e.g., a primary). The final solution is a mixed-strategy Nash equilibrium, if it exists, for
#' the forced-choice environment. This can be used to compare or interpret real-world candidate
#' positioning in multi-stage elections.
#'
#' \strong{Regularization:} The argument \code{lambda} penalizes how far the learned distribution
#' strays from the baseline distribution \code{p_list}. This helps avoid overfitting in high-dimensional
#' designs. Different penalty types can be selected via \code{penalty_type}.
#'
#' \strong{Implementation details:} Under the hood, this function may rely on \pkg{jax} for automatic
#' differentiation. By default, it uses an internal gradient-based approach. If \code{use_optax = TRUE},
#' the \code{optax} library is used for optimization. The function can automatically detect or
#' load a \pkg{conda} environment if specified, though advanced users can pass \code{conda_env_required = TRUE}
#' to enforce that environment activation is mandatory.
#'
#' @seealso
#' \code{\link{cv_strategize}} for cross-validation across candidate values of \code{lambda}.
#'
#' @examples
#' \donttest{
#' # ============================================
#' # Example 1: Basic single-agent optimization
#' # ============================================
#' # Generate synthetic conjoint data
#' set.seed(42)
#' n <- 400  # Number of profiles (200 pairs)
#'
#' # Factor matrix: candidate attributes
#' W <- data.frame(
#'   Gender = sample(c("Male", "Female"), n, replace = TRUE),
#'   Age = sample(c("Young", "Middle", "Old"), n, replace = TRUE),
#'   Party = sample(c("Dem", "Rep"), n, replace = TRUE)
#' )
#'
#' # Simulate outcome: Female + Young candidates preferred
#' latent <- 0.3 * (W$Gender == "Female") +
#'           0.2 * (W$Age == "Young") -
#'           0.1 * (W$Age == "Old")
#' prob <- plogis(latent)
#'
#' # Paired forced-choice: within each pair, one wins
#' pair_id <- rep(1:(n/2), each = 2)
#' Y <- numeric(n)
#' for (p in unique(pair_id)) {
#'   idx <- which(pair_id == p)
#'   winner <- sample(idx, 1, prob = prob[idx])
#'   Y[idx] <- as.integer(seq_along(idx) == which(idx == winner))
#' }
#' profile_order <- rep(1:2, n/2)
#'
#' # Baseline probabilities (uniform assignment)
#' p_list <- list(
#'   Gender = c(Male = 0.5, Female = 0.5),
#'   Age = c(Young = 1/3, Middle = 1/3, Old = 1/3),
#'   Party = c(Dem = 0.5, Rep = 0.5)
#' )
#'
#' # Run strategize to find optimal distribution
#' # (requires conda environment with JAX - see build_backend())
#' result <- strategize(
#'   Y = Y,
#'   W = W,
#'   lambda = 0.1,
#'   pair_id = pair_id,
#'   respondent_id = pair_id,
#'   respondent_task_id = pair_id,
#'   profile_order = profile_order,
#'   p_list = p_list,
#'   diff = TRUE,
#'   nSGD = 50,
#'   compute_se = FALSE
#' )
#'
#' # View optimal distribution
#' print(result$pi_star_point)
#'
#' # View expected outcome under optimal strategy
#' print(result$Q_point)
#' }
#'
#' @md
#' @export

strategize       <-          function(
                                            Y,
                                            W,
                                            X = NULL,
                                            lambda,
                                            varcov_cluster_variable = NULL,
                                            competing_group_variable_respondent = NULL,
                                            competing_group_variable_respondent_proportions = NULL,
                                            competing_group_variable_candidate = NULL,
                                            competing_group_competition_variable_candidate = NULL,
                                            pair_id = NULL,
                                            respondent_id = NULL,
                                            respondent_task_id = NULL,
                                            profile_order = NULL,
                                            p_list = NULL,
                                            slate_list = NULL,
                                            K = 1,
                                            nSGD = 100,
                                            diff = FALSE,
                                            adversarial = FALSE,
                                            adversarial_model_strategy = "four",
                                            include_stage_interactions = NULL,
                                            partial_pooling = NULL,
                                            partial_pooling_strength = 50,
                                            use_regularization = TRUE,
                                            force_gaussian = FALSE,
                                            force_reinforce = FALSE,
                                            a_init_sd = 0.001,
                                            outcome_model_type = "glm",
                                            neural_mcmc_control = NULL,
                                            penalty_type = "KL",
                                            compute_se = FALSE,
                                            se_method = c("full", "implicit"),
                                            conda_env = "strategize_env",
                                            conda_env_required = FALSE,
                                            conf_level = 0.90,
                                            nFolds_glm = 3L,
                                            folds = NULL,
                                            crossfit_q = FALSE,
                                            crossfit_q_control = NULL,
                                            nMonte_adversarial = 5L,
                                            primary_pushforward = "mc",
                                            primary_strength = 1.0,
                                            primary_n_entrants = 1L,
                                            primary_n_field = 1L,
                                            nMonte_Qglm = 100L,
                                            learning_rate_max = 0.001, 
                                            temperature = NULL, 
                                            save_outcome_model = FALSE,
                                            presaved_outcome_model = FALSE,
                                            outcome_model_key = NULL,
                                            use_optax = FALSE,
                                            optim_type = "gd",
                                            optimism = "extragrad",
                                            optimism_coef = 1,
                                            rain_lambda = 1,
                                            rain_gamma = 0.01,
                                            rain_L = NULL,
                                            rain_eta = 0.001,
                                            rain_variant = "alg10_staged",
                                            rain_output = "last",
                                            compute_hessian = TRUE,
                                            hessian_max_dim = 50L,
                                            policy_control = NULL){
  # [1.] ast then dag 
  #   ast is 1, based on sort(unique(competing_group_variable_candidate))[1]
  #   dag is 2, based on sort(unique(competing_group_variable_candidate))[2]
  # [2.] when simplex constrained with holdout, LAST entry is held out 
  
  message("-------------\nstrategize() call has begun...")
  policy_control <- cs_policy_control(policy_control)

  if (!is.logical(force_reinforce) || length(force_reinforce) != 1L || is.na(force_reinforce)) {
    stop("'force_reinforce' must be TRUE or FALSE.", call. = FALSE)
  }
  if (!is.logical(crossfit_q) || length(crossfit_q) != 1L || is.na(crossfit_q)) {
    stop("'crossfit_q' must be TRUE or FALSE.", call. = FALSE)
  }

  autoscale_rain_gamma <- missing(rain_gamma)
  autoscale_rain_eta <- missing(rain_eta)

  # Input validation with clear error messages
  validate_strategize_inputs(
    Y = Y, W = W, X = X, lambda = lambda,
    p_list = p_list, K = K, pair_id = pair_id,
    profile_order = profile_order,
    adversarial = adversarial,
    adversarial_model_strategy = adversarial_model_strategy,
    partial_pooling = partial_pooling,
    partial_pooling_strength = partial_pooling_strength,
    competing_group_variable_respondent = competing_group_variable_respondent,
    competing_group_variable_candidate = competing_group_variable_candidate,
    competing_group_competition_variable_candidate = competing_group_competition_variable_candidate,
    outcome_model_type = outcome_model_type,
    neural_mcmc_control = neural_mcmc_control,
    penalty_type = penalty_type, diff = diff,
    primary_pushforward = primary_pushforward,
    primary_strength = primary_strength,
    primary_n_entrants = primary_n_entrants,
    primary_n_field = primary_n_field,
    rain_lambda = rain_lambda,
    rain_gamma = rain_gamma,
    rain_L = rain_L,
    rain_eta = rain_eta,
    rain_variant = rain_variant,
    rain_output = rain_output
  )

  if (missing(rain_eta) && !is.null(rain_L)) {
    rain_eta <- 1 / (8 * as.numeric(rain_L))
    autoscale_rain_eta <- FALSE
  }
  if (!is.null(rain_L)) {
    rain_L <- as.numeric(rain_L)
  }

  if (autoscale_rain_gamma || autoscale_rain_eta) {
    scaled_rain <- scale_rain_params(
      rain_gamma = rain_gamma,
      rain_eta = rain_eta,
      nSGD = nSGD,
      nSGD_ref = 100L,
      autoscale_gamma = autoscale_rain_gamma,
      autoscale_eta = autoscale_rain_eta
    )
    rain_gamma <- scaled_rain$rain_gamma
    rain_eta <- scaled_rain$rain_eta
  }
  if (isTRUE(adversarial) && is.null(competing_group_competition_variable_candidate)) {
    respondent_groups <- as.character(competing_group_variable_respondent)
    candidate_groups <- as.character(competing_group_variable_candidate)
    competing_group_competition_variable_candidate <- ifelse(
      candidate_groups == respondent_groups,
      "Same",
      "Different"
    )
  }
  primary_pushforward <- tolower(primary_pushforward)
  primary_strength <- as.numeric(primary_strength)
  primary_n_entrants <- ai(primary_n_entrants)
  primary_n_field <- ai(primary_n_field)
  adversarial_model_strategy <- match.arg(tolower(adversarial_model_strategy), c("two", "four", "neural"))
  optimism <- match.arg(optimism, c("none", "ogda", "extragrad", "smp", "rain"))
  if (optimism == "rain") {
    rain_variant <- match.arg(rain_variant, c("alg10_staged", "alg9_single_loop"))
    rain_output <- match.arg(rain_output, c("uniform_half", "last"))
    if (!missing(optimism_coef) && !is.null(optimism_coef)) {
      warning("'optimism_coef' is ignored when optimism = \"rain\"; use rain_lambda instead.", call. = FALSE)
    }
  }
  se_method <- match.arg(se_method, c("full", "implicit"))
  if (use_optax && optimism != "none") {
    stop("Optimistic / extra-gradient updates are only available when use_optax = FALSE.")
  }
  if (outcome_model_type == "neural" && optim_type != "gd") {
    warning("Neural outcome models require gradient-based optimization; setting optim_type = \"gd\".")
    optim_type <- "gd"
  }
  neural_vi_guide <- NULL
  if (identical(outcome_model_type, "neural") &&
      !is.null(neural_mcmc_control) &&
      !is.null(neural_mcmc_control$vi_guide)) {
    neural_vi_guide <- tolower(as.character(neural_mcmc_control$vi_guide)[1L])
  }
  if (isTRUE(compute_se) && identical(neural_vi_guide, "auto_delta")) {
    stop(
      "compute_se = TRUE is not supported when neural_mcmc_control$vi_guide = 'auto_delta'. ",
      "AutoDelta is a point-mass variational guide and does not provide posterior uncertainty for Q/pi SEs.",
      call. = FALSE
    )
  }
  neural_uncertainty_scope <- NULL
  if (identical(outcome_model_type, "neural")) {
    scope_env <- Sys.getenv("STRATEGIZE_NEURAL_UNCERTAINTY_SCOPE")
    neural_uncertainty_scope <- if (nzchar(scope_env)) {
      tolower(scope_env)
    } else if (!is.null(neural_mcmc_control) && !is.null(neural_mcmc_control$uncertainty_scope)) {
      tolower(as.character(neural_mcmc_control$uncertainty_scope)[1L])
    } else {
      NULL
    }
  }
  if (isTRUE(compute_se) && identical(neural_uncertainty_scope, "none")) {
    stop(
      "compute_se = TRUE is not supported when neural_mcmc_control$uncertainty_scope = 'none'. ",
      "Pure maximum-likelihood fits have no posterior uncertainty for Q/pi SEs; ",
      "set compute_se = FALSE or use uncertainty_scope = 'output'.",
      call. = FALSE
    )
  }

  n_bayesian_models <- 1L
  if (!is.null(neural_mcmc_control) &&
      !is.null(neural_mcmc_control$n_bayesian_models)) {
    n_bayesian_models <- as.integer(neural_mcmc_control$n_bayesian_models)
  }
  use_single_neural_model <- isTRUE(adversarial) &&
    outcome_model_type == "neural" &&
    adversarial_model_strategy == "neural" &&
    n_bayesian_models == 1L

  # Set default for include_stage_interactions: TRUE when adversarial_model_strategy == "two"
  if (is.null(include_stage_interactions)) {
    include_stage_interactions <- isTRUE(adversarial) && adversarial_model_strategy == "two"
  }
  if (is.null(partial_pooling)) {
    partial_pooling <- isTRUE(adversarial) && adversarial_model_strategy == "two"
  }
  partial_pooling_strength <- as.numeric(partial_pooling_strength)
  if (!is.finite(partial_pooling_strength) || partial_pooling_strength < 0) {
    stop("'partial_pooling_strength' must be a finite, non-negative numeric value.")
  }
  use_stage_models <- isTRUE(adversarial) &&
    (adversarial_model_strategy == "four" ||
       (adversarial_model_strategy == "two" && isTRUE(include_stage_interactions)))

  # Initialize Hessian-related variables with defaults (may be overwritten in adversarial mode)
  d2Q_da2_ast <- NULL
  d2Q_da2_dag <- NULL
  hessian_available <- FALSE
  hessian_skipped_reason <- if (!adversarial) "not_adversarial" else NULL
  n_params_per_player <- NA_integer_

  # define evaluation environment
  evaluation_environment <- environment()
  if (identical(outcome_model_type, "neural")) {
    strenv$neural_model_env <- evaluation_environment
  }
  
  # add colnames if not available 
  if(!is.null(X)){ if(is.null(colnames(X))){ colnames(X) <- paste0("V",1:ncol(X)) } }
  if(ncol(W) < 2){ use_regularization <- FALSE }

  # load in packages
  if(!"jnp" %in% ls(envir = strenv)) {
    message("Initializing computational environment...")  
    initialize_jax(conda_env = conda_env, conda_env_required = conda_env_required) 
  }
  
  # define compile fxn
  compile_fxn <- function(x, static_argnums=NULL){return(strenv$jax$jit(x, static_argnums=static_argnums))}
  #compile_fxn <- function(x, static_argnums=NULL){ return(x) } ; warning("!!!!\nTURNING COMPILE OFF FOR SANITY ESTABLISHMENT!\n!!!!");

  # setup pretty pi functions
  {
    RenamePiList <- function(pi_){
      for(k_ in 1:length(pi_)){
        pi_[[k_]] <- sapply(1:length(pi_[[k_]]),function(zer){
          names(pi_[[k_]][[zer]]) <- names_list[[zer]][[1]]; list(pi_[[k_]][[zer]]) })
        names( pi_[[k_]]) <- names( names_list )
      }
    return( pi_  ) }
    RejiggerPi <- function(pi_,isSE = F){
      update_these <- f2n(unique(names(regularization_adjust_hash)))
      for(k_ in 1:length(pi_)){
        updates_ <- pi_[[k_]]
        pi_[[k_]] <- p_list_PreRegularization
        pi_[[k_]][update_these] <- updates_
        if(isSE){
          pi_[[k_]][-update_these] <- lapply(pi_[[k_]][-update_these],
                                             function(rzer){rzer[]<-NA;return(rzer)})
        }
      }
    return( pi_ ) }
  }

  nMonte_adversarial <- ai( nMonte_adversarial )
  q_ave <- q_dag_ave <- pi_star_ave <- NULL
  my_model_ast_jnp <- my_model_ast0_jnp <- my_model_dag_jnp <- my_model_dag0_jnp <- NULL
  main_comp_mat <- shadow_comp_mat <- NULL
  dQ_da_ast <- dQ_da_dag <- NULL
  a_i_ast_optimized <- a_i_dag_optimized <- NULL
  pi_star_red_ast <- pi_star_red_dag <- NULL
  SLATE_VEC_dag_jnp <- SLATE_VEC_ast_jnp <- NULL
  w_orig <- W
  MaxMinType <- "TwoRoundSingle"

  temperature_effective <- if (!is.null(temperature)) {
    as.numeric(temperature)
  } else if (identical(outcome_model_type, "neural") && !isTRUE(adversarial)) {
    0.5
  } else {
    0.5
  }
  MNtemp <- strenv$jnp$array(temperature_effective)
  strenv$primary_strength <- strenv$jnp$array(primary_strength, strenv$dtj)
  strenv$adversarial_model_strategy <- adversarial_model_strategy
  glm_family = "gaussian"; glm_outcome_transform <- function(x){x} # identity function
  if(!force_gaussian){ 
    if(mean(unique(Y) %in% c(0,1)) == 1){ 
      glm_family = "binomial"; glm_outcome_transform <- strenv$jax$nn$sigmoid
    } }

  # ensure naming conventions are correct (i.e. in alignment with p_list if available)
  enc <- cs_prepare_W_encoding(
    W = W,
    p_list = p_list,
    unknown = "na",
    align = "none"
  )
  W <- enc$W_idx
  names_list <- enc$names_list

  # get info about # of levels per factor
  # When p_list is provided, use its structure to ensure consistent dimensions across CV folds
  if(!is.null(p_list) & !is.null(names(p_list[[1]]))){
    factor_levels_full <- factor_levels <- sapply(p_list, length)
  } else {
    factor_levels_full <- factor_levels <- apply(W,2,function(zer){length(unique(zer))})
  }

  # model outcomes
  message("Initializing outcome models...")
  holdout_indicator  <-  1*(K == 1)
  if(K > 1 & !use_regularization){ warning("K > 1; Forcing regularization...");use_regularization <- T }
  use_regularization_ORIG <- use_regularization

  RoundsPool <- nRounds <- GroupsPool <- 1
  if(adversarial){
    GroupsPool <- sort(unique(competing_group_variable_candidate))
    if (adversarial_model_strategy == "four") {
      RoundsPool <- c(0, 1)
    } else {
      RoundsPool <- 1
    }
    nRounds <- length(RoundsPool)
  }
  group_sample_sizes <- NULL
  if (isTRUE(adversarial) && adversarial_model_strategy == "two") {
    group_sample_sizes <- rep(NA_real_, length(GroupsPool))
  }

  model_chunks <- c("vcov_OutcomeModel", "main_info", "interaction_info",
                    "interaction_info_PreRegularization", "REGRESSION_PARAMS_jax",
                    "regularization_adjust_hash", "main_dat", "my_mean",
                    "EST_INTERCEPT_tf", "my_model", "EST_COEFFICIENTS_tf",
                    "neural_model_info", "fit_metrics")

  for(Round_ in RoundsPool){
  for(GroupCounter in 1:length(GroupsPool)){
    if (use_single_neural_model && GroupCounter > 1L) {
      next
    }
    print(c(Round_, GroupCounter))
    use_regularization <- use_regularization_ORIG
    if(adversarial == F){ indi_ <- 1:length( Y )  }
    if(adversarial == T){
      if (adversarial_model_strategy %in% c("two", "neural")) {
        if (use_single_neural_model) {
          # Pooled Bayesian model across groups (single differential fit).
          indi_ <- which(competing_group_variable_candidate %in% GroupsPool)
        } else {
          # Pool primary + general tasks for each respondent group.
          indi_ <- which(competing_group_variable_respondent == GroupsPool[GroupCounter] &
                           competing_group_variable_candidate %in% GroupsPool)
        }
      } else {
        if(Round_ == 0){
          indi_ <- which( competing_group_variable_respondent == GroupsPool[GroupCounter] &
                      ( competing_group_competition_variable_candidate == "Same" &
                          competing_group_variable_candidate == GroupsPool[GroupCounter] ) )
          # cbind(competing_group_variable_respondent,competing_group_variable_candidate)[indi_,]
        }
        if(Round_ == 1){
          indi_ <- which( competing_group_variable_respondent == GroupsPool[GroupCounter] &
                            ( competing_group_competition_variable_candidate == "Different" &
                                competing_group_variable_candidate %in% GroupsPool) )
          # this group comes first
          indi_which_CandidateThisGroup <-
                                  which( competing_group_variable_respondent == GroupsPool[GroupCounter] &
                                   ( competing_group_competition_variable_candidate == "Different" &
                                       competing_group_variable_candidate == GroupsPool[GroupCounter]) )
          #cbind(competing_group_variable_respondent,competing_group_variable_candidate)[indi_,]
        }
      }
      if(is.null(competing_group_variable_respondent_proportions)){ 
        strenv$AstProp <- prop.table(table(competing_group_variable_respondent[
                      competing_group_variable_respondent %in% GroupsPool]))[1]
        strenv$DagProp <- prop.table(table(competing_group_variable_respondent[
                          competing_group_variable_respondent %in% GroupsPool]))[2]
      }
      if(!is.null(competing_group_variable_respondent_proportions)){
        # Validate user-supplied proportions: a missing group name yields NA
        # (silent NaN Q* once it reaches JAX) and non-normalized values yield a
        # non-convex population mixture.
        missing_groups <- setdiff(
          GroupsPool[1:2],
          names(competing_group_variable_respondent_proportions)
        )
        if (length(missing_groups) > 0L) {
          stop(sprintf(paste0(
            "competing_group_variable_respondent_proportions must be a named ",
            "vector containing both group levels; missing: %s."
          ), paste(missing_groups, collapse = ", ")), call. = FALSE)
        }
        prop_vals <- as.numeric(
          competing_group_variable_respondent_proportions[GroupsPool[1:2]]
        )
        if (any(!is.finite(prop_vals)) || any(prop_vals < 0)) {
          stop(
            "competing_group_variable_respondent_proportions must be finite and non-negative.",
            call. = FALSE
          )
        }
        prop_total <- sum(prop_vals)
        if (!isTRUE(all.equal(prop_total, 1, tolerance = 1e-6))) {
          if (prop_total <= 0) {
            stop(
              "competing_group_variable_respondent_proportions must sum to a positive value.",
              call. = FALSE
            )
          }
          warning(sprintf(
            "competing_group_variable_respondent_proportions sum to %.4f; renormalizing to 1.",
            prop_total
          ), call. = FALSE)
          prop_vals <- prop_vals / prop_total
        }
        strenv$AstProp <- prop_vals[1L]
        strenv$DagProp <- prop_vals[2L]
      }
    }

    # subset data
    W_ <- as.matrix(W[indi_,]); Y_ <- Y[indi_];
    varcov_cluster_variable_ <- varcov_cluster_variable[indi_]
    pair_id_ <- pair_id[ indi_ ]
    profile_order_ <- if (!is.null(profile_order)) profile_order[indi_] else NULL
    competing_group_competition_variable_candidate_ <- competing_group_competition_variable_candidate[ indi_ ]
    competing_group_variable_respondent_ <- competing_group_variable_respondent[ indi_ ]
    competing_group_variable_candidate_ <- competing_group_variable_candidate[ indi_ ]
    if (isTRUE(adversarial) && adversarial_model_strategy == "two") {
      if (isTRUE(diff) && !is.null(pair_id_) && length(pair_id_) > 0) {
        group_sample_sizes[GroupCounter] <- length(unique(pair_id_))
      } else {
        group_sample_sizes[GroupCounter] <- length(indi_)
      }
    }

    # run models with inputs: W_; Y_; varcov_cluster_variable_;
    if(outcome_model_type == "glm"){
      cs_policy_fit_glm(evaluation_environment, policy_control$.fit_cache)
    }
    if(outcome_model_type == "neural"){ eval(body(generate_ModelOutcome_neural), envir = evaluation_environment) }
    
    # define combined parameter vector & fxn for reextracting intercept & coefficient
    REGRESSION_PARAMS_jax <- strenv$jnp$concatenate(list(EST_INTERCEPT_tf,
                                                         EST_COEFFICIENTS_tf), 0L)

    # Create general coefficients version (with stage adjustments) if available
    # This is used when include_stage_interactions = TRUE with "two" strategy
    if (exists("EST_INTERCEPT_tf_general", inherits = TRUE) &&
        exists("EST_COEFFICIENTS_tf_general", inherits = TRUE)) {
      REGRESSION_PARAMS_jax_general <- strenv$jnp$concatenate(
        list(EST_INTERCEPT_tf_general, EST_COEFFICIENTS_tf_general), 0L
      )
      EST_INTERCEPT_tf_general_store <- EST_INTERCEPT_tf_general
      EST_COEFFICIENTS_tf_general_store <- EST_COEFFICIENTS_tf_general
    } else {
      # No stage interactions - general is same as base
      REGRESSION_PARAMS_jax_general <- REGRESSION_PARAMS_jax
      EST_INTERCEPT_tf_general_store <- EST_INTERCEPT_tf
      EST_COEFFICIENTS_tf_general_store <- EST_COEFFICIENTS_tf
    }

    gather_fxn <- compile_fxn(function(x){
      INTERCEPT_ <- strenv$jnp$expand_dims(strenv$jnp$take(x,0L),0L)
      COEFFS_ <- strenv$jnp$take(x, strenv$jnp$array( 1L:(strenv$jnp$shape(x)[[1]]-1L) ) )
      if(length(COEFFS_$shape)==0){
        COEFFS_ <- strenv$jnp$expand_dims(strenv$jnp$expand_dims(COEFFS_, 0L), 0L) 
      }
      return( list(INTERCEPT_, COEFFS_)) } ) 

    # rename as appropriate
    round_text <- ifelse( Round_==0, yes="0", no="")
    if( (doAst <- (GroupCounter == 1)  ) ){ # do ast
        tmp <- sapply(model_chunks,function(chunk_){ 
          eval(parse(text = sprintf("%s_ast%s_jnp <- %s",chunk_,round_text,chunk_)),envir = evaluation_environment)
        })
    }
    if( !doAst ){ # do dag
        tmp <- sapply(model_chunks,function(chunk_){
          eval(parse(text = sprintf("%s_dag%s_jnp <- %s",chunk_,round_text,chunk_)),envir = evaluation_environment) 
        })
     }
    if (isTRUE(adversarial) && adversarial_model_strategy == "two" && isTRUE(include_stage_interactions)) {
      if (doAst) {
        REGRESSION_PARAMS_jax_general_ast_jnp <- REGRESSION_PARAMS_jax_general
        EST_INTERCEPT_tf_general_ast_jnp <- EST_INTERCEPT_tf_general_store
        EST_COEFFICIENTS_tf_general_ast_jnp <- EST_COEFFICIENTS_tf_general_store
        if (exists("vcov_OutcomeModel_general", inherits = TRUE)) {
          vcov_OutcomeModel_general_ast_jnp <- vcov_OutcomeModel_general
        }
      } else {
        REGRESSION_PARAMS_jax_general_dag_jnp <- REGRESSION_PARAMS_jax_general
        EST_INTERCEPT_tf_general_dag_jnp <- EST_INTERCEPT_tf_general_store
        EST_COEFFICIENTS_tf_general_dag_jnp <- EST_COEFFICIENTS_tf_general_store
        if (exists("vcov_OutcomeModel_general", inherits = TRUE)) {
          vcov_OutcomeModel_general_dag_jnp <- vcov_OutcomeModel_general
        }
      }
    }
    # rm( tmp )
  }
  }

  has_model <- function(suffix) {
    params_name <- paste0("REGRESSION_PARAMS_jax_", suffix, "_jnp")
    if (!exists(params_name, inherits = TRUE)) {
      return(FALSE)
    }
    !is.null(get(params_name, inherits = TRUE))
  }

  copy_model_chunks <- function(source_suffix, target_suffix) {
    for (chunk in model_chunks) {
      src_name <- paste0(chunk, "_", source_suffix, "_jnp")
      dest_name <- paste0(chunk, "_", target_suffix, "_jnp")
      if (!exists(src_name, inherits = TRUE)) {
        next
      }
      if (exists(dest_name, inherits = TRUE)) {
        dest_val <- get(dest_name, inherits = TRUE)
        if (!is.null(dest_val)) {
          next
        }
      }
      assign(dest_name, get(src_name, inherits = TRUE), envir = evaluation_environment)
    }
  }

  if (isTRUE(adversarial) && adversarial_model_strategy %in% c("two", "neural")) {
    copy_model_chunks("ast", "ast0")
    copy_model_chunks("dag", "dag0")
  }

  for (suffix in c("ast0", "dag0", "ast", "dag")) {
    source_suffix <- if (suffix %in% c("dag", "dag0") && has_model("dag")) "dag" else "ast"
    copy_model_chunks(source_suffix, suffix)
  }

  # When using stage interactions with "two" strategy:
  # - ast0/dag0 (primary) use base coefficients (already set)
  # - ast/dag (general) use stage-adjusted coefficients
  if (isTRUE(adversarial) && adversarial_model_strategy == "two" && isTRUE(include_stage_interactions)) {
    message("Applying stage-adjusted coefficients for general election models (ast/dag)...")

    # Update ast model with general coefficients
    if (exists("REGRESSION_PARAMS_jax_general_ast_jnp", inherits = TRUE)) {
      REGRESSION_PARAMS_jax_ast_jnp <- REGRESSION_PARAMS_jax_general_ast_jnp
      EST_INTERCEPT_tf_ast_jnp <- EST_INTERCEPT_tf_general_ast_jnp
      EST_COEFFICIENTS_tf_ast_jnp <- EST_COEFFICIENTS_tf_general_ast_jnp
    }
    if (exists("vcov_OutcomeModel_general_ast_jnp", inherits = TRUE)) {
      vcov_OutcomeModel_ast_jnp <- vcov_OutcomeModel_general_ast_jnp
    }

    # Update dag model with general coefficients
    if (exists("REGRESSION_PARAMS_jax_general_dag_jnp", inherits = TRUE)) {
      REGRESSION_PARAMS_jax_dag_jnp <- REGRESSION_PARAMS_jax_general_dag_jnp
      EST_INTERCEPT_tf_dag_jnp <- EST_INTERCEPT_tf_general_dag_jnp
      EST_COEFFICIENTS_tf_dag_jnp <- EST_COEFFICIENTS_tf_general_dag_jnp
    }
    if (exists("vcov_OutcomeModel_general_dag_jnp", inherits = TRUE)) {
      vcov_OutcomeModel_dag_jnp <- vcov_OutcomeModel_general_dag_jnp
    }
  }
  if (isTRUE(adversarial) && adversarial_model_strategy == "two" && isTRUE(partial_pooling)) {
    pooled_loaded <- FALSE
    get_two_suffix <- function(group) {
      base <- if (!is.null(outcome_model_key)) {
        sprintf("%s_%s_%s", group, 1, outcome_model_key)
      } else {
        sprintf("%s_%s", group, 1)
      }
      sprintf("%s_two", base)
    }
    pooled_file_ast <- sprintf("./StrategizeInternals/coef_pooled_%s.rds",
                               get_two_suffix(GroupsPool[1]))
    pooled_file_dag <- sprintf("./StrategizeInternals/coef_pooled_%s.rds",
                               get_two_suffix(GroupsPool[2]))

    if (isTRUE(presaved_outcome_model) &&
        file.exists(pooled_file_ast) && file.exists(pooled_file_dag)) {
      pooled_ast <- readRDS(pooled_file_ast)
      pooled_dag <- readRDS(pooled_file_dag)
      if (!is.null(pooled_ast$regression_params_primary) &&
          !is.null(pooled_dag$regression_params_primary)) {
        message("Loading pooled outcome coefficients for two-strategy model...")
        REGRESSION_PARAMS_jax_ast0_jnp <- strenv$jnp$array(
          as.numeric(pooled_ast$regression_params_primary),
          dtype = strenv$dtj
        )
        REGRESSION_PARAMS_jax_dag0_jnp <- strenv$jnp$array(
          as.numeric(pooled_dag$regression_params_primary),
          dtype = strenv$dtj
        )
        if (isTRUE(include_stage_interactions) &&
            !is.null(pooled_ast$regression_params_general) &&
            !is.null(pooled_dag$regression_params_general)) {
          REGRESSION_PARAMS_jax_ast_jnp <- strenv$jnp$array(
            as.numeric(pooled_ast$regression_params_general),
            dtype = strenv$dtj
          )
          REGRESSION_PARAMS_jax_dag_jnp <- strenv$jnp$array(
            as.numeric(pooled_dag$regression_params_general),
            dtype = strenv$dtj
          )
        } else {
          REGRESSION_PARAMS_jax_ast_jnp <- REGRESSION_PARAMS_jax_ast0_jnp
          REGRESSION_PARAMS_jax_dag_jnp <- REGRESSION_PARAMS_jax_dag0_jnp
        }

        # Keep intercept/coeff vectors in sync after loading.
        parts_ast0 <- gather_fxn(REGRESSION_PARAMS_jax_ast0_jnp)
        EST_INTERCEPT_tf_ast0_jnp <- parts_ast0[[1]]
        EST_COEFFICIENTS_tf_ast0_jnp <- parts_ast0[[2]]

        parts_dag0 <- gather_fxn(REGRESSION_PARAMS_jax_dag0_jnp)
        EST_INTERCEPT_tf_dag0_jnp <- parts_dag0[[1]]
        EST_COEFFICIENTS_tf_dag0_jnp <- parts_dag0[[2]]

        parts_ast <- gather_fxn(REGRESSION_PARAMS_jax_ast_jnp)
        EST_INTERCEPT_tf_ast_jnp <- parts_ast[[1]]
        EST_COEFFICIENTS_tf_ast_jnp <- parts_ast[[2]]

        parts_dag <- gather_fxn(REGRESSION_PARAMS_jax_dag_jnp)
        EST_INTERCEPT_tf_dag_jnp <- parts_dag[[1]]
        EST_COEFFICIENTS_tf_dag_jnp <- parts_dag[[2]]

        pooled_loaded <- TRUE
      }
    }

    if (!pooled_loaded) {
      if (any(!is.finite(group_sample_sizes))) {
        group_sample_sizes <- vapply(GroupsPool, function(grp) {
          indi_pool <- which(competing_group_variable_respondent == grp &
                               competing_group_variable_candidate %in% GroupsPool)
          if (isTRUE(diff) && !is.null(pair_id) && length(indi_pool) > 0) {
            length(unique(pair_id[indi_pool]))
          } else {
            length(indi_pool)
          }
        }, numeric(1))
      }
      if (length(group_sample_sizes) == 2 && all(is.finite(group_sample_sizes))) {
        n_ast <- group_sample_sizes[1]
        n_dag <- group_sample_sizes[2]
        denom <- n_ast + n_dag

        pool_weight <- function(n) {
          if (!is.finite(n) || n <= 0) {
            return(0)
          }
          w <- partial_pooling_strength / (partial_pooling_strength + n)
          max(0, min(1, w))
        }

        if (denom > 0) {
          pool_params <- function(params_ast, params_dag) {
            params_ast_np <- strenv$np$array(params_ast)
            params_dag_np <- strenv$np$array(params_dag)
            strenv$np$divide(
              strenv$np$add(strenv$np$multiply(n_ast, params_ast_np),
                            strenv$np$multiply(n_dag, params_dag_np)),
              denom
            )
          }
          shrink_params <- function(params, pool_np, weight) {
            params_np <- strenv$np$array(params)
            strenv$np$add(strenv$np$multiply(1 - weight, params_np),
                          strenv$np$multiply(weight, pool_np))
          }

          message("Applying partial pooling to two-strategy outcome models...")
          pool_base_np <- pool_params(REGRESSION_PARAMS_jax_ast0_jnp,
                                      REGRESSION_PARAMS_jax_dag0_jnp)
          w_ast <- pool_weight(n_ast)
          w_dag <- pool_weight(n_dag)

          REGRESSION_PARAMS_jax_ast0_jnp <- strenv$jnp$array(
            shrink_params(REGRESSION_PARAMS_jax_ast0_jnp, pool_base_np, w_ast),
            dtype = strenv$dtj
          )
          REGRESSION_PARAMS_jax_dag0_jnp <- strenv$jnp$array(
            shrink_params(REGRESSION_PARAMS_jax_dag0_jnp, pool_base_np, w_dag),
            dtype = strenv$dtj
          )

          if (isTRUE(include_stage_interactions)) {
            pool_gen_np <- pool_params(REGRESSION_PARAMS_jax_ast_jnp,
                                       REGRESSION_PARAMS_jax_dag_jnp)
            REGRESSION_PARAMS_jax_ast_jnp <- strenv$jnp$array(
              shrink_params(REGRESSION_PARAMS_jax_ast_jnp, pool_gen_np, w_ast),
              dtype = strenv$dtj
            )
            REGRESSION_PARAMS_jax_dag_jnp <- strenv$jnp$array(
              shrink_params(REGRESSION_PARAMS_jax_dag_jnp, pool_gen_np, w_dag),
              dtype = strenv$dtj
            )
          } else {
            REGRESSION_PARAMS_jax_ast_jnp <- REGRESSION_PARAMS_jax_ast0_jnp
            REGRESSION_PARAMS_jax_dag_jnp <- REGRESSION_PARAMS_jax_dag0_jnp
          }

          # Keep intercept/coeff vectors in sync after pooling.
          parts_ast0 <- gather_fxn(REGRESSION_PARAMS_jax_ast0_jnp)
          EST_INTERCEPT_tf_ast0_jnp <- parts_ast0[[1]]
          EST_COEFFICIENTS_tf_ast0_jnp <- parts_ast0[[2]]

          parts_dag0 <- gather_fxn(REGRESSION_PARAMS_jax_dag0_jnp)
          EST_INTERCEPT_tf_dag0_jnp <- parts_dag0[[1]]
          EST_COEFFICIENTS_tf_dag0_jnp <- parts_dag0[[2]]

          parts_ast <- gather_fxn(REGRESSION_PARAMS_jax_ast_jnp)
          EST_INTERCEPT_tf_ast_jnp <- parts_ast[[1]]
          EST_COEFFICIENTS_tf_ast_jnp <- parts_ast[[2]]

          parts_dag <- gather_fxn(REGRESSION_PARAMS_jax_dag_jnp)
          EST_INTERCEPT_tf_dag_jnp <- parts_dag[[1]]
          EST_COEFFICIENTS_tf_dag_jnp <- parts_dag[[2]]

          if (isTRUE(save_outcome_model)) {
            dir.create('./StrategizeInternals',showWarnings=FALSE)
            pooled_ast <- list(
              regression_params_primary = as.numeric(strenv$np$array(REGRESSION_PARAMS_jax_ast0_jnp)),
              regression_params_general = as.numeric(strenv$np$array(REGRESSION_PARAMS_jax_ast_jnp))
            )
            pooled_dag <- list(
              regression_params_primary = as.numeric(strenv$np$array(REGRESSION_PARAMS_jax_dag0_jnp)),
              regression_params_general = as.numeric(strenv$np$array(REGRESSION_PARAMS_jax_dag_jnp))
            )
            saveRDS(pooled_ast, file = pooled_file_ast)
            saveRDS(pooled_dag, file = pooled_file_dag)
          }
        }
      }
    }
  }
  message("Done initializing outcome models & starting optimization sequence...")

  n_main_params <- nrow( main_info )
  if(is.null(p_list)){
    p_list <- cs_default_p_list(W = w_orig, threshold = 0.1, warn = TRUE, factor_names = colnames(W))
  }
  if(!is.null(p_list)){
    if(any(names(p_list) != colnames(W))){  stop("p_list and W not aligned") }
    p_list_full <- p_list
    p_vec_full_PreRegularization <- p_list_full
    p_list_PreRegularization <- p_list
    p_vec <- unlist(lapply(p_list,function(zer){zer[-length(zer)]}))
    p_vec_full <- unlist(lapply(p_list,function(zer){zer}))
  }

  message("Defining some preliminary objects...")
  strenv$ParameterizationType <- ifelse( holdout_indicator == 0,
                                  yes = "Full", no = "Implicit" ) 
  #strenv$d_locator_full <- strenv$d_locator_use
  d_locator_full <- as.integer(unlist(lapply(seq_along(factor_levels), function(l_d) {
    rep(l_d, times = factor_levels[l_d])
  }), use.names = FALSE))
  d_locator <- as.integer(unlist(lapply(seq_along(factor_levels), function(l_d) {
    rep(l_d, times = factor_levels[l_d] - 1L)
  }), use.names = FALSE))
  strenv$nUniqueFactors <- as.integer(length(unique(as.vector(d_locator))))
  strenv$nUniqueLevelsByFactors <- as.integer( factor_levels )
  strenv$d_locator_use <- strenv$jnp$array(
                                    ifelse(strenv$ParameterizationType == "Implicit", 
                                           yes = list(d_locator), 
                                           no = list(d_locator_full))[[1]],
                                    dtype = strenv$jnp$int32 )
  
  # p logic 
  p_vec_sum_prime <- unlist(tapply(1:length(p_vec),d_locator,function(er){
    sapply(er,function(re){sum(p_vec[er[!er %in% re]])}) }))
  p_vec_sum_prime_full <- unlist(tapply(1:length(p_vec_full),d_locator_full,function(er){
    sapply(er,function(re){sum(p_vec_full[er[!er %in% re]])}) }))
  main_indices_i0 <- strenv$jnp$array((ai(1:n_main_params-1L)),strenv$jnp$int32)
  inter_indices_i0 <- NULL; if( n_main_params != EST_COEFFICIENTS_tf$size){ 
    inter_indices_i0 <- strenv$jnp$array((ai(((n_main_params+1):EST_COEFFICIENTS_tf$size)-1L)),strenv$jnp$int32)
  }
  if(strenv$ParameterizationType == "Implicit"){ p_vec_use <- p_vec; p_vec_sum_prime_use <- p_vec_sum_prime }
  if(strenv$ParameterizationType == "Full"){ p_vec_use <- p_vec_full; p_vec_sum_prime_use <- p_vec_sum_prime_full }

  if(optim_type != "gd"){
    initialize_ExactSol <- paste(deparse(generate_ExactSol), collapse="\n")
    initialize_ExactSol <- gsub(initialize_ExactSol,pattern="function \\(\\)", replacement="")
    eval( parse( text = initialize_ExactSol ), envir = evaluation_environment )
    if(strenv$ParameterizationType == "Implicit"){ getPiStar_exact <- generate_ExactSolImplicit }
    if(strenv$ParameterizationType == "Full"){ getPiStar_exact <- generate_ExactSolExplicit }
  }

  # pi in constrained space using gradient ascent
  p_vec_tf <- strenv$jnp$array(as.matrix(p_vec_use),dtype = strenv$dtj)
  inv_learning_rate <- strenv$jnp$array(1., dtype = strenv$dtj)

  # LR updates, etc.
  GetInvLR <- compile_fxn(function(inv_learning_rate,grad_i){
    # WN grad
    #return( (strenv$jnp$add(inv_learning_rate,strenv$jnp$divide(strenv$jnp$sum(strenv$jnp$square(grad_i)), inv_learning_rate))) )

    # Adagrad-norm
    return( (strenv$jnp$add(inv_learning_rate,strenv$jnp$sum(strenv$jnp$square(grad_i)))))
  })
  GetUpdatedParameters <- compile_fxn(function(a_vec, grad_i, inv_learning_rate_i){
    return( strenv$jnp$add(a_vec, strenv$jnp$multiply(strenv$jnp$reciprocal(inv_learning_rate_i), grad_i)))
  })

  a_vec_init_mat <- as.matrix(unlist( lapply(p_list, function(zer){ c(compositions::alr( t((zer)))) }) ) )
  a_vec_init_ast <- strenv$jnp$array(a_vec_init_mat+rnorm(length(a_vec_init_mat),sd = a_init_sd), strenv$dtj)
  a_vec_init_dag <- strenv$jnp$array(a_vec_init_mat+rnorm(length(a_vec_init_mat),sd = a_init_sd*adversarial), strenv$dtj)
  
  LabelSmoothingFxn <- (function(x, epsilon = 0.01){
      return( (1 - epsilon) * x + epsilon / strenv$jnp$array( x$shape[[1]] )$astype(x$dtype) ) })
  a2Simplex <- compile_fxn(function(a_){
    orig_dtype <- a_$dtype
    work_dtype <- if (identical(orig_dtype, strenv$jnp$float16)) strenv$jnp$float32 else orig_dtype
    a_work <- a_$astype(work_dtype)
    aOnSimplex <- tapply(1:nrow(a_structure),a_structure$d,function(zer){
      logits_explicit <- strenv$jnp$reshape(
        strenv$jnp$take(a_work, n2int(as.matrix(zer - 1L))),
        list(-1L, 1L)
      )
      logits_full <- strenv$jnp$concatenate(
        list(logits_explicit, strenv$jnp$zeros(list(1L, 1L), dtype = work_dtype)),
        axis = 0L
      )
      probs_full <- strenv$jax$nn$softmax(logits_full, axis = 0L)
      OnSimplex_ <- strenv$jnp$take(
        probs_full,
        strenv$jnp$arange(as.integer(length(zer))),
        axis = 0L
      )
      OnSimplex_ <- LabelSmoothingFxn( OnSimplex_ )$astype(orig_dtype)
      return( list( OnSimplex_ ) ) })
    names(aOnSimplex) <- NULL
    return(  strenv$jnp$concatenate(aOnSimplex,0L) )
  })
  a2FullSimplex <- compile_fxn(function(a_){
    # assumes holdout category is LAST 
    orig_dtype <- a_$dtype
    work_dtype <- if (identical(orig_dtype, strenv$jnp$float16)) strenv$jnp$float32 else orig_dtype
    a_work <- a_$astype(work_dtype)
    aOnSimplex <- tapply(1:nrow(a_structure_leftoutLdminus1),a_structure_leftoutLdminus1$d,function(zer){
      logits_explicit <- strenv$jnp$reshape(
        strenv$jnp$take(a_work, n2int(as.matrix(as.array(zer - 1L)))),
        list(-1L, 1L)
      )
      logits_full <- strenv$jnp$concatenate(
        list(logits_explicit, strenv$jnp$zeros(list(1L, 1L), dtype = work_dtype)), # last category is logit 0 (exp(0) = 1)
        axis = 0L
      )
      OnSimplex_ <- strenv$jax$nn$softmax(logits_full, axis = 0L)
      OnSimplex_ <- LabelSmoothingFxn( OnSimplex_ )$astype(orig_dtype)
      return( list( OnSimplex_ ) ) })
    names( aOnSimplex ) <- NULL
    return( strenv$jnp$concatenate(aOnSimplex,0L)  )
  })
  strenv$OneTf_flat <- strenv$jnp$squeeze(strenv$OneTf <- strenv$jnp$array(matrix(1L), strenv$dtj)$flatten(), 0L)
  Neg2_tf <- strenv$jnp$array(-2., strenv$dtj)

  message("Defining Q functions..")
  a2Simplex_optim <- ifelse( holdout_indicator == 1 ,
                             yes = list(a2Simplex),
                             no = list(a2FullSimplex) )[[1]]
  pi_star_value_init_ast <- a2Simplex_optim( a_vec_init_ast ) # a_ = a_vec_init_ast
  pi_star_value_init_dag <- a2Simplex_optim( a_vec_init_dag )
  
  if(adversarial){ stopifnot(length(unique(competing_group_variable_respondent))==2) }
  if(adversarial){ stopifnot(length(unique(competing_group_variable_candidate))==2) }

  # define Q functions
  environment(getQStar_single) <- evaluation_environment
  getQStar_single <- compile_fxn( getQStar_single )

  # multiround material
  for(DisaggreateQ in ifelse(adversarial, yes = list(c(F,T)), no = list(F))[[1]]){
    # general specifications
    getQStar_diff_ <- paste(deparse(getQStar_diff_BASE),collapse="\n")
    getQStar_diff_ <- gsub(getQStar_diff_, pattern = "Q_DISAGGREGATE",
                           replacement = sprintf("T == %s", DisaggreateQ))
    getQStar_diff_ <- eval( parse( text = getQStar_diff_ ), envir = evaluation_environment )

    # specifications for case (getQStar_diff_MultiGroup getQStar_diff_SingleGroup)
    eval(parse(text = sprintf("getQStar_diff_%sGroup <- compile_fxn( getQStar_diff_ )", 
                              ifelse(DisaggreateQ, yes = "Multi", no = "Single") )))
  }

  glm_pair_helpers <- if (outcome_model_type == "glm" && adversarial) {
    cs_policy_module()$GLMPairs(main_indices_i0,
      if (is.null(inter_indices_i0)) integer(0) else inter_indices_i0,
      if (is.null(inter_indices_i0)) integer(0) else as.integer(interaction_info$dl_index_adj - 1L),
      if (is.null(inter_indices_i0)) integer(0) else as.integer(interaction_info$dplp_index_adj - 1L),
      binomial = identical(glm_family, "binomial"), ast_prop = as.numeric(strenv$AstProp),
      dag_prop = as.numeric(strenv$DagProp), strength = as.numeric(primary_strength))
  } else NULL

  # Pretty Pi function
  {
    length_full_simplex <- length( unique( unlist( w_orig ) ) )
    length_simplex_use <- sum(  factor_levels  )

    # setup pretty pi
    add_to_term <- 1*rev(!duplicated(rev(d_locator)))
    # d_locator + add_to_term - CONFIRM DROP ??
    pi_star_value_loc <- rep(NA, times = n_main_params)
    if(strenv$ParameterizationType == "Implicit"){
      pi_star_value_loc_shadow <- rep(NA,times=length(unique(d_locator)))
      atShadow <- atSpot <- 0; for(ra in 1:length(pi_star_value_loc)){
        isLast <- sum(d_locator[ra:length(d_locator)] %in% d_locator[ra])==1
        if(!isLast){
          atSpot <- atSpot + 1 ;pi_star_value_loc[ra] <- atSpot
        }
        if(isLast){
          atSpot <- atSpot + 1
          pi_star_value_loc[ra] <- atSpot

          # account for shadow component
          atShadow <- atShadow + 1
          atSpot <- atSpot + 1
          pi_star_value_loc_shadow[atShadow] <- atSpot
        }
      }

      # re-normalize - go back from pretty for q
      {
        split_vec <- rep(0,times = length_simplex_use )
        split_vec[pi_star_value_loc_shadow] <- 1
        split_vec <- rev(cumsum(rev(split_vec)))
        split_vec <- cumsum(!duplicated(split_vec))
      }
      main_comp_mat <- matrix(0, ncol = n_main_params, nrow = length_simplex_use)
      main_comp_mat <- strenv$jnp$array(sapply(1:length(pi_star_value_loc),function(zer){
        main_comp_mat[pi_star_value_loc[zer],zer] <- 1
        return( main_comp_mat[,zer] ) }),strenv$dtj)
      strenv$main_comp_mat <- main_comp_mat

      shadow_comp_mat <- matrix(0, ncol = n_main_params, nrow = length_simplex_use)
      shadow_comp_mat <- strenv$jnp$array( sapply(1:length(pi_star_value_loc_shadow),function(zer){
        shadow_comp_mat[pi_star_value_loc_shadow[zer],zer] <- 1
        return( shadow_comp_mat[,zer] ) }),strenv$dtj)
      strenv$shadow_comp_mat <- shadow_comp_mat
    }

    split_vec_full <- as.integer(unlist(lapply(seq_along(factor_levels), function(xz) {
      rep(xz, times = factor_levels[xz])
    }), use.names = FALSE))
    split_vec_use <- ifelse(strenv$ParameterizationType == "Implicit",
                            yes = list(split_vec), no = list(split_vec_full))[[1]]
  }

  strenv$getPrettyPi <- compile_fxn( getPrettyPi_R <- getPrettyPi, static_argnums = 1L )
  strenv$getPrettyPi_diff <- compile_fxn(getPrettyPi_diff_R <- ifelse(strenv$ParameterizationType=="Implicit",
                                  yes = list( getPrettyPi_R ),
                                  no = list(function(x, a=NULL,b=NULL,c=NULL,d=NULL){x}))[[1]], 
                                  static_argnums = 1L)
  strenv$a2Simplex_diff_use <- ifelse(strenv$ParameterizationType == "Implicit",
                               yes = list(a2Simplex),
                               no = list(a2FullSimplex))[[1]]

  ## get exact result (eligible only for single-party Gaussian GLM with L2 penalty, lambda > 0,
  ## and strict interior + strictly concave tangent-space Hessian across ALL clusters 1..K)
  exact_eligible <- identical(optim_type, "tryboth") &&
    identical(outcome_model_type, "glm") &&
    identical(glm_family, "gaussian") &&
    identical(penalty_type, "L2") &&
    !isTRUE(adversarial) &&
    !isTRUE(diff) &&
    length(lambda) == 1L &&
    is.finite(lambda) &&
    lambda > 0

  check_exact_cluster_valid <- function(coef_tf_k) {
    pi_full_k <- tryCatch({
      as.numeric(strenv$np$array(
        strenv$getPrettyPi(
          getPiStar_exact(coef_tf_k),
          strenv$ParameterizationType,
          strenv$d_locator_use,
          strenv$main_comp_mat,
          strenv$shadow_comp_mat
        )
      ))
    }, error = function(e) numeric(0))

    if (length(pi_full_k) != length(split_vec_full) || any(!is.finite(pi_full_k))) {
      return(FALSE)
    }
    # Require strict interior simplex membership so unconstrained KKT derivatives remain valid
    if (any(pi_full_k <= 1e-6) || any(pi_full_k >= 1.0 - 1e-6)) {
      return(FALSE)
    }
    fac_sums <- as.numeric(tapply(pi_full_k, split_vec_full, sum))
    if (any(!is.finite(fac_sums)) || any(abs(fac_sums - 1.0) > 1e-5)) {
      return(FALSE)
    }

    # Verify strict negative definiteness of the quadratic objective Hessian on the simplex tangent space
    coef_num_k <- tryCatch(as.numeric(strenv$np$array(coef_tf_k)), error = function(e) numeric(0))
    if (length(coef_num_k) < n_main_params || any(!is.finite(coef_num_k))) {
      return(FALSE)
    }
    d_vec_main <- if (!is.null(main_info$d_adj) && length(main_info$d_adj) == nrow(main_info)) {
      main_info$d_adj
    } else {
      main_info$d
    }
    Gamma_num <- matrix(0.0, nrow = n_main_params, ncol = n_main_params)
    if (!is.null(inter_indices_i0) && as.integer(inter_indices_i0$size) > 0L &&
        !is.null(interaction_info) && nrow(interaction_info) > 0L &&
        length(coef_num_k) >= n_main_params + nrow(interaction_info)) {
      inter_coefs_k <- coef_num_k[n_main_params + seq_len(nrow(interaction_info))]
      id_m <- paste(d_vec_main, main_info$l, sep = "_")
      int_d <- if (!is.null(interaction_info$d_adj)) interaction_info$d_adj else interaction_info$d
      int_dp <- if (!is.null(interaction_info$dp_adj)) interaction_info$dp_adj else interaction_info$dp
      i1 <- match(paste(int_d, interaction_info$l, sep = "_"), id_m)
      i2 <- match(paste(int_dp, interaction_info$lp, sep = "_"), id_m)
      valid_r <- which(!is.na(i1) & !is.na(i2))
      for (r_idx in valid_r) {
        Gamma_num[i1[[r_idx]], i2[[r_idx]]] <- inter_coefs_k[[r_idx]]
        Gamma_num[i2[[r_idx]], i1[[r_idx]]] <- inter_coefs_k[[r_idx]]
      }
    }
    if (identical(strenv$ParameterizationType, "Implicit")) {
      H_red <- Gamma_num - 2.0 * as.numeric(lambda) * diag(n_main_params)
      for (d_val in unique(d_vec_main)) {
        idx_d <- which(d_vec_main == d_val)
        H_red[idx_d, idx_d] <- H_red[idx_d, idx_d] - 2.0 * as.numeric(lambda)
      }
    } else {
      H_full <- Gamma_num - 2.0 * as.numeric(lambda) * diag(n_main_params)
      Z_blocks <- lapply(unique(d_vec_main), function(d_val) {
        idx_d <- which(d_vec_main == d_val)
        L_d <- length(idx_d)
        if (L_d <= 1L) return(NULL)
        blk <- matrix(0.0, nrow = n_main_params, ncol = L_d - 1L)
        blk[idx_d[seq_len(L_d - 1L)], ] <- diag(L_d - 1L)
        blk[idx_d[[L_d]], ] <- -1.0
        blk
      })
      Z_blocks <- Z_blocks[!vapply(Z_blocks, is.null, logical(1L))]
      if (!length(Z_blocks)) {
        return(TRUE)
      }
      Z_mat <- do.call(cbind, Z_blocks)
      H_red <- crossprod(Z_mat, H_full %*% Z_mat)
    }
    H_red <- 0.5 * (H_red + t(H_red))
    if (any(!is.finite(H_red))) {
      return(FALSE)
    }
    eigs <- tryCatch(eigen(H_red, symmetric = TRUE, only.values = TRUE)$values,
                     error = function(e) NA_real_)
    all(is.finite(eigs)) && max(eigs) < -1e-6 * max(1.0, abs(as.numeric(lambda)))
  }

  pi_star_exact <- -10
  exact_all_clusters_ok <- FALSE
  if (exact_eligible) {
    if (K > 1L) {
      if (exists("my_mean_full", inherits = TRUE) && !is.null(my_mean_full) &&
          ncol(as.matrix(my_mean_full)) >= K) {
        cluster_checks <- vapply(seq_len(K), function(k_idx) {
          coef_k <- strenv$jnp$array(as.matrix(my_mean_full[-1L, k_idx]), dtype = strenv$dtj)
          check_exact_cluster_valid(coef_k)
        }, logical(1L))
        exact_all_clusters_ok <- all(cluster_checks)
      }
    } else {
      exact_all_clusters_ok <- check_exact_cluster_valid(EST_COEFFICIENTS_tf)
    }
    if (exact_all_clusters_ok) {
      pi_star_exact <- strenv$np$array(
        strenv$getPrettyPi(
          getPiStar_exact(EST_COEFFICIENTS_tf),
          strenv$ParameterizationType,
          strenv$d_locator_use,
          strenv$main_comp_mat,
          strenv$shadow_comp_mat
        )
      )
    }
  }

  use_exact <- isTRUE(exact_eligible) && isTRUE(exact_all_clusters_ok)
  use_gd <- !use_exact
  if( use_gd ){

  # define GD function
  p_vec_full_jnp <- strenv$jnp$array( as.matrix( p_vec_full ) )
  SLATE_VEC_ast_jnp <- SLATE_VEC_dag_jnp <- p_vec_jnp <- strenv$jnp$array(   as.matrix(p_vec)   )
  if(!is.null(slate_list)){ 
    SLATE_VEC_ast_jnp <- strenv$jnp$array( as.matrix( unlist(lapply(slate_list[[1]],function(zer){
      return( zer[-length(zer)] )# last position holdout 
      })) ) )
    SLATE_VEC_dag_jnp <- strenv$jnp$array( as.matrix( unlist(lapply(slate_list[[2]],function(zer){
      return( zer[-length(zer)] )# last position holdout 
      })) ) )
    # mean( names(unlist(slate_list[[1]])) == names(unlist(slate_list[[2]])) ) # target of 1 
  }
  
  if(use_optax == T){
      
      for(sfx in c("ast", "dag")){
        # Lr schedule 
        LR_schedule <- strenv$optax$warmup_cosine_decay_schedule(
                                              warmup_steps =  max(c(4L,0.1*nSGD)),
                                              decay_steps = max(c(4L,0.9*nSGD)),
                                              init_value = learning_rate_max/100, 
                                              peak_value = learning_rate_max, 
                                              end_value =  learning_rate_max/100)
        # model partition + setup state
        assign(name_optimizer <- paste0("optax_optimizer_", sfx), 
               strenv$optax$chain(
                 #strenv$optax$scale(-1),strenv$optax$scale_by_rss(initial_accumulator_value = 0.01)  
                 strenv$optax$scale(-1), strenv$optax$adabelief(LR_schedule)
          ))
        assign(paste0("opt_state_", sfx), eval(parse(text=name_optimizer))$init(strenv$jnp$array(get(paste0("a_vec_init_", sfx)))))
        assign(paste0("jit_apply_updates_", sfx), compile_fxn(strenv$optax$apply_updates))
        assign(paste0("jit_update_", sfx), compile_fxn( eval(parse(text=name_optimizer))$update))
      }
  }

  message("Defining gd function...")
  # bring functions into env and compile as needed
  strenv$getMultinomialSamp <- strenv$jax$jit(
    getMultinomialSamp_R,
    static_argnums = 3L,
    static_argnames = c("ParameterizationType")
  )
  strenv$getMultinomialSampHard <- strenv$jax$jit(
    getMultinomialSampHard_R,
    static_argnums = 3L,
    static_argnames = c("ParameterizationType")
  )
  environment(getQPiStar_gd) <- evaluation_environment
  }

  # get jax seed into correct type
  jax_seed <- strenv$jax$random$PRNGKey( ai(runif(1,1,1000)) )
  policy_rain_eta <- if (is.null(rain_eta)) {
    if (is.null(rain_L)) max(learning_rate_max, 1e-8) else 1 / (8 * rain_L)
  } else rain_eta
  policy_schedule <- cs_policy_schedule(nSGD, optimism, rain_lambda %||% 0,
    rain_gamma %||% 0, rain_L, policy_rain_eta, rain_output)
  policy_loop_runner <- NULL

  # Obtain solution via exact calculation
  message("Starting optimization...")
  q_star_OUTER <- q_star_se_OUTER <- q_reference_OUTER <- pi_star_se_list_OUTER <- pi_star_list_OUTER <- replicate(n = K, list())
  for(k_clust in 1:K){
  if(K > 1){
    message(sprintf("Optimizing cluster %s of %s...",k_clust, K))
    ################################################
    # WARNING: Operational only in average case mode
    EST_INTERCEPT_tf <- strenv$jnp$array(t( my_mean_full[1,k_clust] ) )
    EST_COEFFICIENTS_tf <- strenv$jnp$array(as.matrix( my_mean_full[-1,k_clust] ) )
    REGRESSION_PARAMS_jax <- strenv$jnp$array(strenv$jnp$concatenate(list(EST_INTERCEPT_tf,
                                                                          EST_COEFFICIENTS_tf),0L))
    REGRESSION_PARAMS_jax_ast_jnp <- REGRESSION_PARAMS_jax
    REGRESSION_PARAMS_jax_dag_jnp <- REGRESSION_PARAMS_jax_ast0_jnp <- REGRESSION_PARAMS_jax_ast_jnp

    # reset covariates
    vcov_OutcomeModel_ast_jnp <- vcov_OutcomeModel_dag_jnp <- vcov_OutcomeModel_ast0_jnp <- vcov_OutcomeModel_dag0_jnp <- vcov_OutcomeModel_jnp <- vcov_OutcomeModel_by_k[[ k_clust ]]
  }
    
  # exact approach
  if(use_exact){
    gc()
    message("Optimization type: Exact")
    FxnForJacobian <- function(  INPUT_  ){
      EST_INTERCEPT_tf_ <- INPUT_[[1]]
      EST_COEFFICIENTS_tf_  <- INPUT_[[2]]
      pi_star_full_exact <- pi_star_full <- strenv$getPrettyPi( pi_star_reduced <- 
                                                           getPiStar_exact(EST_COEFFICIENTS_tf_), 
                                                           strenv$ParameterizationType,
                                                           strenv$d_locator_use,       
                                                           strenv$main_comp_mat,   
                                                           strenv$shadow_comp_mat)
      q_star_exact <- q_star <- getQStar_single(pi_star_ast = pi_star_reduced,
                                                pi_star_dag = pi_star_reduced,
                                                EST_INTERCEPT_tf_ast = EST_INTERCEPT_tf_,
                                                EST_COEFFICIENTS_tf_ast = EST_COEFFICIENTS_tf_,
                                                EST_INTERCEPT_tf_dag = EST_INTERCEPT_tf_,
                                                EST_COEFFICIENTS_tf_dag = EST_COEFFICIENTS_tf_)
      results_vec <- strenv$jnp$concatenate(list(q_star, 
                                                 pi_star_full),0L)
      return( results_vec )
    }
    results_vec <- FxnForJacobian( list(EST_INTERCEPT_tf,EST_COEFFICIENTS_tf) )
    n_out_exact <- as.integer(results_vec$shape[[1L]])
    n_coef_exact <- as.integer(EST_COEFFICIENTS_tf$shape[[1L]])
    jacobian_mat <- NULL
    if (compute_se) {
      jacobian_mat <- strenv$jax$jacobian(FxnForJacobian, 0L)(list(EST_INTERCEPT_tf,
                                                               EST_COEFFICIENTS_tf))

      # reshape jacobian explicitly to (M, 1) and (M, P)
      jacobian_mat_exact <- jacobian_mat <- cbind(
        matrix(as.numeric(strenv$np$array(jacobian_mat[[1L]])), nrow = n_out_exact, ncol = 1L),
        matrix(as.numeric(strenv$np$array(jacobian_mat[[2L]])), nrow = n_out_exact, ncol = n_coef_exact)
      )
    }
    vcov_OutcomeModel_blocks <- if (compute_se) list(vcov_OutcomeModel_ast_jnp) else NULL
    vcov_OutcomeModel_concat <- if (compute_se) vcov_OutcomeModel_ast_jnp else NULL
    q_star_exact <- q_star <- strenv$np$array( strenv$jnp$take(results_vec, 0L) )
    pi_star_full <- strenv$np$array( strenv$jnp$take(results_vec,
                                                     strenv$jnp$arange(3L, n_out_exact),
                                                     axis = 0L))
    pi_star_reduced_exact <- getPiStar_exact(EST_COEFFICIENTS_tf)
    pi_star_red_ast <- strenv$jnp$array(as.matrix(strenv$np$array(pi_star_reduced_exact)))
    pi_star_red_dag <- pi_star_red_ast
  }

  # define main Q function in different cases
  if(!adversarial & !diff){ QFXN <- getQStar_single }
  if(!adversarial & diff){ QFXN <- getQStar_diff_SingleGroup }
  if(adversarial & diff){ QFXN <- getQStar_diff_MultiGroup }
  if(use_gd){
    message("Optimization type: Gradient ascent")

    # perform main gd runs + inference
    # first do ave case analysis
    p_vec_full_ast_jnp <- p_vec_full_dag_jnp <- p_vec_full_jnp

    # initialize QMonte fxns 
    InitializeQMonteFxns_impl <- if (outcome_model_type == "neural") {
      if (adversarial && primary_pushforward == "multi") {
        InitializeQMonteFxns_MultiCandidate
      } else {
        InitializeQMonteFxns_MCSampling
      }
    } else if (adversarial && primary_pushforward == "mc") {
      InitializeQMonteFxns_MCSampling
    } else if (adversarial && primary_pushforward == "multi") {
      InitializeQMonteFxns_MultiCandidate
    } else {
      InitializeQMonteFxns
    }
    InitializeQMonteFxns_ <- paste(deparse(InitializeQMonteFxns_impl),collapse="\n")
    InitializeQMonteFxns_ <- gsub(InitializeQMonteFxns_, pattern = "function \\(\\)", replacement = "")
    InitializeQMonteFxns_ <- eval( parse( text = InitializeQMonteFxns_ ), envir = evaluation_environment )
    if (isTRUE(policy_control$.evaluation_only)) {
      return(cs_policy_evaluation_context(evaluation_environment))
    }
    # A runner belongs to this fitted model/cluster; never share it across fits.
    policy_loop_runner <- NULL

    # setup gd functions dparams
    environment(FullGetQStar_) <- evaluation_environment # keep to avoid having to pass all subparameters like nMonte 
    #FullGetQStar_ <- compile_fxn(FullGetQStar_, static_argnums = (static_q <- c(18L:19L) - 1L))
    FullGetQStar_ <- compile_fxn(FullGetQStar_, static_argnums = (static_q <- NULL))
    dQ_da_ast <- compile_fxn(strenv$jax$value_and_grad(FullGetQStar_, argnums = 0L),
                             static_argnums = static_q)
    dQ_da_dag <- compile_fxn(strenv$jax$value_and_grad(FullGetQStar_, argnums = 1L),
                             static_argnums = static_q)

    # Create Hessian functions for equilibrium geometry analysis (conditionally)
    # Only for adversarial mode - Hessians verify Nash equilibrium saddle point geometry
    n_params_per_player <- as.integer(strenv$np$array(a_vec_init_ast$shape[[1]]))

    if (adversarial) {
      should_compute_hessian <- compute_hessian && (n_params_per_player <= hessian_max_dim)

      if (should_compute_hessian) {
        message(sprintf("Creating Hessian functions (D=%d parameters per player)", n_params_per_player))
        d2Q_da2_ast <- compile_fxn(strenv$jax$hessian(FullGetQStar_, argnums = 0L),
                                   static_argnums = static_q)
        d2Q_da2_dag <- compile_fxn(strenv$jax$hessian(FullGetQStar_, argnums = 1L),
                                   static_argnums = static_q)
        hessian_available <- TRUE
        hessian_skipped_reason <- NULL
      } else if (!compute_hessian) {
        message("Skipping Hessian computation (compute_hessian=FALSE)")
        hessian_available <- FALSE
        hessian_skipped_reason <- "user_disabled"
      } else {
        message(sprintf("Skipping Hessian computation (D=%d > hessian_max_dim=%d)",
                        n_params_per_player, hessian_max_dim))
        hessian_available <- FALSE
        hessian_skipped_reason <- "high_dimension"
      }
    }
    # For non-adversarial mode, defaults set at initialization are used:
    # hessian_available = FALSE, hessian_skipped_reason = "not_adversarial"

    # perform GD 
    q_with_pi_star_full <- getQPiStar_gd(
      REGRESSION_PARAMETERS_ast   = REGRESSION_PARAMS_jax_ast_jnp,   #  1
      REGRESSION_PARAMETERS_dag   = REGRESSION_PARAMS_jax_dag_jnp,   #  2
      REGRESSION_PARAMETERS_ast0  = REGRESSION_PARAMS_jax_ast0_jnp,  #  3
      REGRESSION_PARAMETERS_dag0  = REGRESSION_PARAMS_jax_dag0_jnp,  #  4
      P_VEC_FULL_ast              = p_vec_full_ast_jnp,              #  5
      P_VEC_FULL_dag              = p_vec_full_dag_jnp,              #  6
      SLATE_VEC_ast               = SLATE_VEC_ast_jnp,               #  7
      SLATE_VEC_dag               = SLATE_VEC_dag_jnp,               #  8
      LAMBDA                      = strenv$jnp$array(lambda),        #  9
      SEED                        = jax_seed,                        # 10
      functionList                = list(dQ_da_ast, 
                                         dQ_da_dag,
                                         QFXN),  # 11
      a_i_ast                     = a_vec_init_ast,                   # 12
      a_i_dag                     = a_vec_init_dag,                   # 13
      
      functionReturn              = TRUE,                             # 14
      gd_full_simplex             = TRUE,                             # 15
      quiet                       = FALSE,                            # 16
      optimism                    = optimism,                         # 17
      optimism_coef               = optimism_coef,                    # 18
      rain_lambda                 = rain_lambda,                      # 19
      rain_gamma                  = rain_gamma,                       # 20
      rain_L                      = rain_L,                           # 21
      rain_eta                    = rain_eta,                         # 22
      rain_variant                = rain_variant,                     # 23
      rain_output                 = rain_output,                      # 24
      force_reinforce             = force_reinforce                   # 25
    )
    dQ_da_ast <- q_with_pi_star_full[[2]]$dQ_da_ast
    dQ_da_dag <- q_with_pi_star_full[[2]]$dQ_da_dag
    a_i_ast_optimized <- q_with_pi_star_full[[2]]$a_i_ast
    a_i_dag_optimized <- q_with_pi_star_full[[2]]$a_i_dag
    QFXN <- q_with_pi_star_full[[2]]$QFXN
    q_with_pi_star_full <- strenv$jnp$array(q_with_pi_star_full[[1]], strenv$dtj)
    
    inv_learning_rate_ast_vec <- cs_policy_numeric_history(strenv$inv_learning_rate_ast_vec)
    grad_mag_ast_vec <- cs_policy_numeric_history(strenv$grad_mag_ast_vec)
    grad_mag_dag_vec <- cs_policy_numeric_history(strenv$grad_mag_dag_vec)
    loss_ast_vec <- cs_policy_numeric_history(strenv$loss_ast_vec)
    loss_dag_vec <- cs_policy_numeric_history(strenv$loss_dag_vec)

    # Both representations come from the same accepted final policy.
    pi_star_red_ast <- strenv$a2Simplex_diff_use(a_i_ast_optimized)
    pi_star_red_dag <- strenv$a2Simplex_diff_use(a_i_dag_optimized)

    q_star_gd <- q_star <- strenv$np$array(  q_with_pi_star_full )[1]
    # sanity check: 
    # strenv$np$array(  q_with_pi_star_full )[1]  - sum(strenv$np$array(  q_with_pi_star_full )[2:3]*c(strenv$AstProp, strenv$DagProp)) 
    pi_star_full_gd <- pi_star_full <- strenv$np$array( q_with_pi_star_full )[-c(1:3)]

    jacobian_mat_gd <- jacobian_mat <- NULL
    vcov_OutcomeModel_concat <- vcov_OutcomeModel_blocks <- NULL
    if(compute_se){
      message("Computing SEs...")
      # Preserve convergence history before jacrev re-runs getQPiStar_gd.
      convergence_cache <- list(
        extragrad_eval_points = strenv$extragrad_eval_points,
        grad_mag_ast_vec = strenv$grad_mag_ast_vec,
        grad_mag_dag_vec = strenv$grad_mag_dag_vec,
        loss_ast_vec = strenv$loss_ast_vec,
        loss_dag_vec = strenv$loss_dag_vec,
        inv_learning_rate_ast_vec = strenv$inv_learning_rate_ast_vec,
        inv_learning_rate_dag_vec = strenv$inv_learning_rate_dag_vec,
        objective_gradient_mode = strenv$objective_gradient_mode,
        reinforce_baseline_ast_vec = strenv$reinforce_baseline_ast_vec,
        reinforce_baseline_dag_vec = strenv$reinforce_baseline_dag_vec,
        reinforce_reward_mean_ast_vec = strenv$reinforce_reward_mean_ast_vec,
        reinforce_reward_mean_dag_vec = strenv$reinforce_reward_mean_dag_vec,
        reinforce_reward_var_ast_vec = strenv$reinforce_reward_var_ast_vec,
        reinforce_reward_var_dag_vec = strenv$reinforce_reward_var_dag_vec,
        reinforce_nonfinite_ast_steps = strenv$reinforce_nonfinite_ast_steps,
        reinforce_nonfinite_dag_steps = strenv$reinforce_nonfinite_dag_steps,
        rain_lambda_vec = strenv$rain_lambda_vec,
        rain_lambda_s_vec = strenv$rain_lambda_s_vec,
        rain_lambda_sum_vec = strenv$rain_lambda_sum_vec,
        rain_stage_idx = strenv$rain_stage_idx,
        rain_anchor_bar_norm_ast = strenv$rain_anchor_bar_norm_ast,
        rain_anchor_bar_norm_dag = strenv$rain_anchor_bar_norm_dag
      )
      vcov_OutcomeModel_blocks <- list(vcov_OutcomeModel_ast_jnp,
        vcov_OutcomeModel_dag_jnp, vcov_OutcomeModel_ast0_jnp, vcov_OutcomeModel_dag0_jnp)
      # Keep the compatibility field sparse, and use the blocks for arithmetic.
      vcov_OutcomeModel_concat <- if (all(vapply(vcov_OutcomeModel_blocks,
          function(x) is.null(dim(x)), logical(1)))) {
        unlist(vcov_OutcomeModel_blocks, use.names = FALSE)
      } else Matrix::bdiag(lapply(vcov_OutcomeModel_blocks, function(x) {
        if (is.null(dim(x))) Matrix::Diagonal(x = x) else x
      }))

      se_method_effective <- se_method
      if (se_method_effective == "full") {
        differentiated_args <- list(REGRESSION_PARAMS_jax_ast_jnp,
          REGRESSION_PARAMS_jax_dag_jnp, REGRESSION_PARAMS_jax_ast0_jnp,
          REGRESSION_PARAMS_jax_dag0_jnp)
        full_policy_output <- function(theta) {
          getQPiStar_gd(theta[[1L]], theta[[2L]], theta[[3L]], theta[[4L]],
                                    p_vec_full_ast_jnp,
                                    p_vec_full_dag_jnp,
                                    SLATE_VEC_ast_jnp, 
                                    SLATE_VEC_dag_jnp,
                                    strenv$jnp$array(  lambda  ),
                                    jax_seed,
                                    functionList = list(dQ_da_ast,
                                                        dQ_da_dag,
                                                        QFXN),
                                    functionReturn = F,
                                    a_i_ast = a_vec_init_ast, 
                                    a_i_dag = a_vec_init_dag, 
                                    gd_full_simplex = T,
                                    quiet = F,
                                    optimism = optimism,
                                    optimism_coef = optimism_coef,
                                    rain_lambda = rain_lambda,
                                    rain_gamma = rain_gamma,
                                    rain_L = rain_L,
                                    rain_eta = rain_eta,
                                    rain_variant = rain_variant,
                                    rain_output = rain_output,
                                    force_reinforce = force_reinforce
          )
        }
        jacobian_parts <- cs_policy_module()$chunked_jacrev(full_policy_output,
          differentiated_args, chunk_size = policy_control$se_chunk_size)
        jacobian_mat_gd <- jacobian_mat <- do.call(cbind, lapply(jacobian_parts, as.matrix))
      } else {
        message("Computing SEs via implicit differentiation...")
        reshape_jac <- function(jac){
          strenv$jnp$reshape(jac, list(jac$shape[[1L]], -1L))
        }
        as_jac_list <- function(jac_list){
          if (is.list(jac_list)) {
            return(jac_list)
          }
          list(jac_list)
        }
        concat_jac <- function(jac_list){
          jac_list <- as_jac_list(jac_list)
          strenv$jnp$concatenate(lapply(jac_list, reshape_jac), axis = 1L)
        }

        StationarityFxn <- function(a_i_ast, a_i_dag,
                                    REGRESSION_PARAMETERS_ast,
                                    REGRESSION_PARAMETERS_dag,
                                    REGRESSION_PARAMETERS_ast0,
                                    REGRESSION_PARAMETERS_dag0,
                                    SEED_IN_LOOP){
          SEED_IN_LOOP <- strenv$jax$lax$stop_gradient(SEED_IN_LOOP)
          REGRESSION_PARAMETERS_ast <- gather_fxn(REGRESSION_PARAMETERS_ast)
          INTERCEPT_ast_ <- REGRESSION_PARAMETERS_ast[[1]]
          COEFFICIENTS_ast_ <- REGRESSION_PARAMETERS_ast[[2]]

          INTERCEPT_dag0_ <- INTERCEPT_ast0_ <- INTERCEPT_dag_ <- INTERCEPT_ast_
          COEFFICIENTS_dag0_ <- COEFFICIENTS_ast0_ <- COEFFICIENTS_dag_ <- COEFFICIENTS_ast_
          if(adversarial){
            REGRESSION_PARAMETERS_dag <- gather_fxn(REGRESSION_PARAMETERS_dag)
            INTERCEPT_dag_ <- REGRESSION_PARAMETERS_dag[[1]]
            COEFFICIENTS_dag_ <- REGRESSION_PARAMETERS_dag[[2]]
          }
          if(adversarial && isTRUE(use_stage_models)){
            REGRESSION_PARAMETERS_ast0 <- gather_fxn(REGRESSION_PARAMETERS_ast0)
            INTERCEPT_ast0_ <- REGRESSION_PARAMETERS_ast0[[1]]
            COEFFICIENTS_ast0_ <- REGRESSION_PARAMETERS_ast0[[2]]

            REGRESSION_PARAMETERS_dag0 <- gather_fxn(REGRESSION_PARAMETERS_dag0)
            INTERCEPT_dag0_ <- REGRESSION_PARAMETERS_dag0[[1]]
            COEFFICIENTS_dag0_ <- REGRESSION_PARAMETERS_dag0[[2]]
          }

          grad_ast <- dQ_da_ast(  a_i_ast, a_i_dag,
                                  INTERCEPT_ast_,  COEFFICIENTS_ast_,
                                  INTERCEPT_dag_,  COEFFICIENTS_dag_,
                                  INTERCEPT_ast0_, COEFFICIENTS_ast0_,
                                  INTERCEPT_dag0_, COEFFICIENTS_dag0_,
                                  p_vec_full_ast_jnp, p_vec_full_dag_jnp,
                                  SLATE_VEC_ast_jnp, SLATE_VEC_dag_jnp,
                                  strenv$jnp$array(  lambda  ),
                                  Q_SIGN_ <- strenv$jnp$array(1.),
                                  SEED_IN_LOOP
                                  )[[2]]
          grad_ast <- strenv$jnp$reshape(grad_ast, list(-1L))
          if(!adversarial){
            return(grad_ast)
          }
          grad_dag <- dQ_da_dag(  a_i_ast, a_i_dag,
                                  INTERCEPT_ast_,  COEFFICIENTS_ast_,
                                  INTERCEPT_dag_,  COEFFICIENTS_dag_,
                                  INTERCEPT_ast0_, COEFFICIENTS_ast0_,
                                  INTERCEPT_dag0_, COEFFICIENTS_dag0_,
                                  p_vec_full_ast_jnp, p_vec_full_dag_jnp,
                                  SLATE_VEC_ast_jnp, SLATE_VEC_dag_jnp,
                                  strenv$jnp$array(  lambda  ),
                                  Q_SIGN_ <- strenv$jnp$array(-1.),
                                  SEED_IN_LOOP
                                  )[[2]]
          grad_dag <- strenv$jnp$reshape(grad_dag, list(-1L))
          strenv$jnp$concatenate(list(grad_ast, grad_dag), 0L)
        }

        OutputFxn <- function(a_i_ast, a_i_dag,
                              REGRESSION_PARAMETERS_ast,
                              REGRESSION_PARAMETERS_dag,
                              REGRESSION_PARAMETERS_ast0,
                              REGRESSION_PARAMETERS_dag0,
                              SEED_IN_LOOP){
          SEED_IN_LOOP <- strenv$jax$lax$stop_gradient(SEED_IN_LOOP)
          REGRESSION_PARAMETERS_ast <- gather_fxn(REGRESSION_PARAMETERS_ast)
          INTERCEPT_ast_ <- REGRESSION_PARAMETERS_ast[[1]]
          COEFFICIENTS_ast_ <- REGRESSION_PARAMETERS_ast[[2]]

          INTERCEPT_dag0_ <- INTERCEPT_ast0_ <- INTERCEPT_dag_ <- INTERCEPT_ast_
          COEFFICIENTS_dag0_ <- COEFFICIENTS_ast0_ <- COEFFICIENTS_dag_ <- COEFFICIENTS_ast_
          if(adversarial){
            REGRESSION_PARAMETERS_dag <- gather_fxn(REGRESSION_PARAMETERS_dag)
            INTERCEPT_dag_ <- REGRESSION_PARAMETERS_dag[[1]]
            COEFFICIENTS_dag_ <- REGRESSION_PARAMETERS_dag[[2]]
          }
          if(adversarial && isTRUE(use_stage_models)){
            REGRESSION_PARAMETERS_ast0 <- gather_fxn(REGRESSION_PARAMETERS_ast0)
            INTERCEPT_ast0_ <- REGRESSION_PARAMETERS_ast0[[1]]
            COEFFICIENTS_ast0_ <- REGRESSION_PARAMETERS_ast0[[2]]

            REGRESSION_PARAMETERS_dag0 <- gather_fxn(REGRESSION_PARAMETERS_dag0)
            INTERCEPT_dag0_ <- REGRESSION_PARAMETERS_dag0[[1]]
            COEFFICIENTS_dag0_ <- REGRESSION_PARAMETERS_dag0[[2]]
          }

          pi_star_ast_full_simplex_ <- getPrettyPi( pi_star_ast_<-strenv$a2Simplex_diff_use(a_i_ast),
                                                    strenv$ParameterizationType,
                                                    strenv$d_locator_use,
                                                    strenv$main_comp_mat,
                                                    strenv$shadow_comp_mat)
          pi_star_dag_full_simplex_ <- getPrettyPi( pi_star_dag_<-strenv$a2Simplex_diff_use(a_i_dag),
                                                    strenv$ParameterizationType,
                                                    strenv$d_locator_use,
                                                    strenv$main_comp_mat,
                                                    strenv$shadow_comp_mat)

          if(!adversarial){
            average_case_eval <- evaluate_average_case_q(
              pi_star_ast = pi_star_ast_,
              pi_star_dag = pi_star_dag_,
              INTERCEPT_ast_ = INTERCEPT_ast_,
              COEFFICIENTS_ast_ = COEFFICIENTS_ast_,
              INTERCEPT_dag_ = INTERCEPT_dag_,
              COEFFICIENTS_dag_ = COEFFICIENTS_dag_,
              seed_in = SEED_IN_LOOP,
              phase = "report",
              outcome_model_type = outcome_model_type,
              glm_family = glm_family,
              nMonte_Qglm = nMonte_Qglm,
              temperature = MNtemp,
              ParameterizationType = strenv$ParameterizationType,
              d_locator_use = strenv$d_locator_use,
              q_fxn = QFXN,
              single_party = !isTRUE(diff),
              force_reinforce = force_reinforce
            )
            q_star_f <- average_case_eval$q_vec
            SEED_IN_LOOP <- average_case_eval$seed_next
          }
          if(adversarial){
            adversarial_eval <- evaluate_adversarial_q(
              pi_star_ast = pi_star_ast_,
              pi_star_dag = pi_star_dag_,
              a_i_ast, a_i_dag,
              INTERCEPT_ast_ = INTERCEPT_ast_,
              COEFFICIENTS_ast_ = COEFFICIENTS_ast_,
              INTERCEPT_dag_ = INTERCEPT_dag_,
              COEFFICIENTS_dag_ = COEFFICIENTS_dag_,
              INTERCEPT_ast0_ = INTERCEPT_ast0_,
              COEFFICIENTS_ast0_ = COEFFICIENTS_ast0_,
              INTERCEPT_dag0_ = INTERCEPT_dag0_,
              COEFFICIENTS_dag0_ = COEFFICIENTS_dag0_,
              P_VEC_FULL_ast_ = p_vec_full_ast_jnp,
              P_VEC_FULL_dag_ = p_vec_full_dag_jnp,
              SLATE_VEC_ast_ = SLATE_VEC_ast_jnp,
              SLATE_VEC_dag_ = SLATE_VEC_dag_jnp,
              LAMBDA_ = strenv$jnp$array(lambda),
              Q_SIGN = strenv$jnp$array(1.),
              seed_in = SEED_IN_LOOP,
              phase = "report",
              outcome_model_type = outcome_model_type,
              glm_family = glm_family,
              nMonte_Qglm = nMonte_Qglm,
              nMonte_adversarial = nMonte_adversarial,
              primary_pushforward = primary_pushforward,
              primary_n_entrants = primary_n_entrants,
              primary_n_field = primary_n_field,
              temperature = MNtemp,
              ParameterizationType = strenv$ParameterizationType,
              d_locator_use = strenv$d_locator_use
            )
            q_star_val <- reshape_scalar_q_value(adversarial_eval$q_ast,
                                                 pi_star_ast_full_simplex_)
            q_star_f <- strenv$jnp$concatenate(list(q_star_val, q_star_val, q_star_val), 0L)
            SEED_IN_LOOP <- adversarial_eval$seed_next
          }

          strenv$jnp$concatenate(list(q_star_f,
                                      pi_star_ast_full_simplex_,
                                      pi_star_dag_full_simplex_), 0L)
        }

        dF_da_list <- if (adversarial) {
          strenv$jax$jacrev(StationarityFxn, 0L:1L)
        } else {
          strenv$jax$jacrev(StationarityFxn, 0L)
        }
        dF_da_list <- dF_da_list(
          a_i_ast_optimized,
          a_i_dag_optimized,
          REGRESSION_PARAMS_jax_ast_jnp,
          REGRESSION_PARAMS_jax_dag_jnp,
          REGRESSION_PARAMS_jax_ast0_jnp,
          REGRESSION_PARAMS_jax_dag0_jnp,
          jax_seed
        )
        dF_dtheta_list <- strenv$jax$jacrev(StationarityFxn, 2L:5L)(
          a_i_ast_optimized,
          a_i_dag_optimized,
          REGRESSION_PARAMS_jax_ast_jnp,
          REGRESSION_PARAMS_jax_dag_jnp,
          REGRESSION_PARAMS_jax_ast0_jnp,
          REGRESSION_PARAMS_jax_dag0_jnp,
          jax_seed
        )
        dF_da_mat <- concat_jac(dF_da_list)
        dF_dtheta_mat <- concat_jac(dF_dtheta_list)

        da_dtheta <- strenv$jnp$linalg$solve(
          dF_da_mat,
          strenv$jnp$negative(dF_dtheta_mat)
        )

        g_a_list <- if (adversarial) {
          strenv$jax$jacrev(OutputFxn, 0L:1L)
        } else {
          strenv$jax$jacrev(OutputFxn, 0L)
        }
        g_a_list <- g_a_list(
          a_i_ast_optimized,
          a_i_dag_optimized,
          REGRESSION_PARAMS_jax_ast_jnp,
          REGRESSION_PARAMS_jax_dag_jnp,
          REGRESSION_PARAMS_jax_ast0_jnp,
          REGRESSION_PARAMS_jax_dag0_jnp,
          jax_seed
        )
        g_theta_list <- strenv$jax$jacrev(OutputFxn, 2L:5L)(
          a_i_ast_optimized,
          a_i_dag_optimized,
          REGRESSION_PARAMS_jax_ast_jnp,
          REGRESSION_PARAMS_jax_dag_jnp,
          REGRESSION_PARAMS_jax_ast0_jnp,
          REGRESSION_PARAMS_jax_dag0_jnp,
          jax_seed
        )
        g_a_mat <- concat_jac(g_a_list)
        g_theta_mat <- concat_jac(g_theta_list)

        jacobian_mat <- strenv$jnp$add(g_theta_mat, strenv$jnp$matmul(g_a_mat, da_dtheta))
        jacobian_mat_gd <- jacobian_mat <- as.matrix(strenv$np$array(jacobian_mat))
      }
      # plot(colMeans(abs(jacobian_mat_gd)))
      strenv$extragrad_eval_points <- convergence_cache$extragrad_eval_points
      strenv$grad_mag_ast_vec <- convergence_cache$grad_mag_ast_vec
      strenv$grad_mag_dag_vec <- convergence_cache$grad_mag_dag_vec
      strenv$loss_ast_vec <- convergence_cache$loss_ast_vec
      strenv$loss_dag_vec <- convergence_cache$loss_dag_vec
      strenv$inv_learning_rate_ast_vec <- convergence_cache$inv_learning_rate_ast_vec
      strenv$inv_learning_rate_dag_vec <- convergence_cache$inv_learning_rate_dag_vec
      strenv$objective_gradient_mode <- convergence_cache$objective_gradient_mode
      strenv$reinforce_baseline_ast_vec <- convergence_cache$reinforce_baseline_ast_vec
      strenv$reinforce_baseline_dag_vec <- convergence_cache$reinforce_baseline_dag_vec
      strenv$reinforce_reward_mean_ast_vec <- convergence_cache$reinforce_reward_mean_ast_vec
      strenv$reinforce_reward_mean_dag_vec <- convergence_cache$reinforce_reward_mean_dag_vec
      strenv$reinforce_reward_var_ast_vec <- convergence_cache$reinforce_reward_var_ast_vec
      strenv$reinforce_reward_var_dag_vec <- convergence_cache$reinforce_reward_var_dag_vec
      strenv$reinforce_nonfinite_ast_steps <- convergence_cache$reinforce_nonfinite_ast_steps
      strenv$reinforce_nonfinite_dag_steps <- convergence_cache$reinforce_nonfinite_dag_steps
      strenv$rain_lambda_vec <- convergence_cache$rain_lambda_vec
      strenv$rain_lambda_s_vec <- convergence_cache$rain_lambda_s_vec
      strenv$rain_lambda_sum_vec <- convergence_cache$rain_lambda_sum_vec
      strenv$rain_stage_idx <- convergence_cache$rain_stage_idx
      strenv$rain_anchor_bar_norm_ast <- convergence_cache$rain_anchor_bar_norm_ast
      strenv$rain_anchor_bar_norm_dag <- convergence_cache$rain_anchor_bar_norm_dag
    }
  }

  # the first three entries of output are:
  # Qhat_population, Qhat_ast, Qhat_dag
  if (compute_se) {
    vcov_PiStar <- cs_policy_covariance(jacobian_mat, vcov_OutcomeModel_blocks)
    policy_variances <- diag(vcov_PiStar)
  } else {
    vcov_PiStar <- NULL
    policy_variances <- rep(0, if (use_gd) q_with_pi_star_full$shape[[1L]] else results_vec$shape[[1L]])
  }
  q_star <- as.matrix(q_star)
  q_star_se <- sqrt(policy_variances[1L])

  # In-sample Q at the reference (randomization) policy p_list, evaluated via
  # the same report-phase estimator as q_star so the two are on identical
  # semantics (raw QFXN for exact-eval specs, MC draws otherwise).
  q_reference_in_sample_k <- tryCatch({
    qref_parts_ast <- gather_fxn(REGRESSION_PARAMS_jax_ast_jnp)
    qref_parts_dag <- gather_fxn(REGRESSION_PARAMS_jax_dag_jnp)
    if (!adversarial) {
      qref_eval <- evaluate_average_case_q(
        pi_star_ast = p_vec_tf,
        pi_star_dag = p_vec_tf,
        INTERCEPT_ast_ = qref_parts_ast[[1]],
        COEFFICIENTS_ast_ = qref_parts_ast[[2]],
        INTERCEPT_dag_ = qref_parts_dag[[1]],
        COEFFICIENTS_dag_ = qref_parts_dag[[2]],
        seed_in = jax_seed,
        phase = "report",
        outcome_model_type = outcome_model_type,
        glm_family = glm_family,
        nMonte_Qglm = nMonte_Qglm,
        temperature = MNtemp,
        ParameterizationType = strenv$ParameterizationType,
        d_locator_use = strenv$d_locator_use,
        q_fxn = QFXN,
        single_party = !isTRUE(diff),
        force_reinforce = force_reinforce
      )
      as.numeric(strenv$np$array(qref_eval$q_vec))[1]
    } else {
      qref_parts_ast0 <- gather_fxn(REGRESSION_PARAMS_jax_ast0_jnp)
      qref_parts_dag0 <- gather_fxn(REGRESSION_PARAMS_jax_dag0_jnp)
      # Reference = both players at p_list; alr(p_list) without init noise.
      qref_a_ref <- strenv$jnp$array(a_vec_init_mat, strenv$dtj)
      qref_eval <- evaluate_adversarial_q(
        pi_star_ast = p_vec_tf,
        pi_star_dag = p_vec_tf,
        a_i_ast = qref_a_ref,
        a_i_dag = qref_a_ref,
        INTERCEPT_ast_ = qref_parts_ast[[1]],
        COEFFICIENTS_ast_ = qref_parts_ast[[2]],
        INTERCEPT_dag_ = qref_parts_dag[[1]],
        COEFFICIENTS_dag_ = qref_parts_dag[[2]],
        INTERCEPT_ast0_ = qref_parts_ast0[[1]],
        COEFFICIENTS_ast0_ = qref_parts_ast0[[2]],
        INTERCEPT_dag0_ = qref_parts_dag0[[1]],
        COEFFICIENTS_dag0_ = qref_parts_dag0[[2]],
        P_VEC_FULL_ast_ = p_vec_full_ast_jnp,
        P_VEC_FULL_dag_ = p_vec_full_dag_jnp,
        SLATE_VEC_ast_ = SLATE_VEC_ast_jnp,
        SLATE_VEC_dag_ = SLATE_VEC_dag_jnp,
        LAMBDA_ = strenv$jnp$array(lambda),
        Q_SIGN = strenv$jnp$array(1.),
        seed_in = jax_seed,
        phase = "report",
        outcome_model_type = outcome_model_type,
        glm_family = glm_family,
        nMonte_Qglm = nMonte_Qglm,
        nMonte_adversarial = nMonte_adversarial,
        primary_pushforward = primary_pushforward,
        primary_n_entrants = primary_n_entrants,
        primary_n_field = primary_n_field,
        temperature = MNtemp,
        ParameterizationType = strenv$ParameterizationType,
        d_locator_use = strenv$d_locator_use
      )
      # $q_ast, not $q_max, to match the report-phase extraction for q_star.
      as.numeric(strenv$np$array(qref_eval$q_ast))[1]
    }
  }, error = function(e) NA_real_)
  if (!length(q_reference_in_sample_k) || !is.numeric(q_reference_in_sample_k) ||
      !is.finite(q_reference_in_sample_k[[1]])) {
    q_reference_in_sample_k <- NA_real_
  }
  pi_star_numeric <- strenv$np$array( pi_star_full ) # - c(1:3) already extracted 

  # drop the q part
  if(diff == T){ 
    pi_star_se <- sqrt(  policy_variances[-c(1:3)] )
  }
  if(diff == F){
    # CHECK HERE - CHECK 
    take_indices <- 1:length( pi_star_numeric )
    if(use_gd){ take_indices <- 1:(length(pi_star_numeric)/2 )  }
    pi_star_numeric <- pi_star_numeric[take_indices]
    pi_star_se <- sqrt(  policy_variances[-c(1:3)][take_indices] )
    
    # setup pretty pi's
    pi_star_se_list <- pi_star_list <- list()
    pi_star_list$k1 <- (  split(pi_star_numeric, split_vec_use) ) # previously split_vec
    pi_star_se_list$k1 <- (  split(pi_star_se, split_vec_use) )
  }
  if(diff == T){
    pi_star_se_list <- pi_star_list <- list()
    pi_star_list$k1 <- split(pi_star_numeric[1:length(p_vec_full)], split_vec_use)
    pi_star_se_list$k1 <- split(pi_star_se[1:length(p_vec_full)], split_vec_use)

    # save jnp for later
    pi_star_vec_jnp <- strenv$jnp$array(as.matrix(pi_star_numeric[1:length(p_vec_full)]))
    pi_star_dag_vec_jnp <- strenv$jnp$array(as.matrix(pi_star_numeric[-c(1:length(p_vec_full))]))
    pi_star_list$k2 <- split(pi_star_numeric[-c(1:length(p_vec_full))], split_vec_use)
    pi_star_se_list$k2 <- split(pi_star_se[-c(1:length(p_vec_full))], split_vec_use)
  }

  # re-jig to account for regularization
  pi_star_list <- RejiggerPi(pi_ = pi_star_list, isSE = F  )
  pi_star_se_list <- RejiggerPi(pi_ = pi_star_se_list, isSE = T  )
  
  # append to outer list for K > 1 case
  pi_star_list_OUTER[[k_clust]] <- (pi_star_list <- RenamePiList(  pi_star_list  ))
  pi_star_se_list_OUTER[[k_clust]] <- (pi_star_se_list <- RenamePiList(  pi_star_se_list  ))
  q_star_OUTER[[k_clust]] <- q_star
  q_star_se_OUTER[[k_clust]] <- q_star_se
  q_reference_OUTER[[k_clust]] <- q_reference_in_sample_k
  } # end loop k in 1, ..., K

  q_reference_in_sample <- unlist( q_reference_OUTER )

  # reset names for K > 1 case
  if(K > 1){
    pi_star_list <- lapply(pi_star_list_OUTER, function(l_){ l_$k1 })
    names( pi_star_list ) <- paste("k",  1:K, sep = "")

    pi_star_se_list <- lapply(pi_star_se_list_OUTER, function(l_){ l_$k1 })
    names( pi_star_se_list ) <- paste("k",  1:K, sep = "")

    q_star <- unlist( q_star_OUTER )
    q_star_se <- unlist( q_star_se_OUTER )
    names(q_star_se) <- names(q_star) <- paste("k",  1:K, sep = "")
    names(q_reference_in_sample) <- paste("k",  1:K, sep = "")
  }
  q_gain_in_sample <- as.numeric(q_star) - as.numeric(q_reference_in_sample)
  names(q_gain_in_sample) <- names(q_reference_in_sample)

  for(sign_ in c(-1,1)){
    bound_ <- lapply(1:max(c(length(GroupsPool),K)),function(k_){
       l_ <- sapply(1:length(pi_star_list[[k_]]),function(zer){
          ret_ <- list( pi_star_list[[k_]][[zer]] + sign_*abs(qnorm((1-conf_level)/2))*pi_star_se_list[[k_]][[zer]] )
          names(ret_) <- names(pi_star_list[[k_]])[zer]
          return(    ret_   )   })
       return(l_) })
    names(bound_) <- paste("k",1:length(bound_),sep="")
    if(sign_ == -1){ lowerList <- bound_ }
    if(sign_ == 1){ upperList <- bound_ }
  }

  if(!diff){
    # Set _vec_jnp to full pi_star, but keep pi_star_red_ast/dag in reduced form for QFXN compatibility
    pi_star_dag_vec_jnp <- pi_star_vec_jnp <- pi_star_numeric
    p_vec_full_ast_jnp <- p_vec_full_dag_jnp <- p_vec_full
  }
  
  if(adversarial){
    names(pi_star_list) <- names(pi_star_list) <- GroupsPool
    if(compute_se){
      names(lowerList) <- names(upperList) <- GroupsPool
      names(pi_star_se_list) <- GroupsPool
    }
  }
  
  # append to strenv 
  strenv$dQ_da_ast          <- dQ_da_ast
  strenv$dQ_da_dag          <- dQ_da_dag
  strenv$QFXN               <- QFXN
  strenv$getQPiStar_gd      <- getQPiStar_gd

  # Build interpretable summaries for outcome models
  outcome_model_view <- (function() {
    to_scalar <- function(x) {
      if (is.null(x)) return(NA_real_)
      out <- tryCatch(as.numeric(x), error = function(e) NULL)
      if (!is.null(out) && length(out) > 0 && is.finite(out[1])) return(out[1])
      out <- tryCatch(as.numeric(strenv$np$array(x)), error = function(e) NA_real_)
      if (length(out) == 0) return(NA_real_)
      out[1]
    }

    to_numeric <- function(x) {
      if (is.null(x)) return(numeric(0))
      out <- tryCatch(as.numeric(x), error = function(e) NULL)
      if (!is.null(out) && length(out) > 0) return(out)
      out <- tryCatch(as.numeric(strenv$np$array(x)), error = function(e) numeric(0))
      out
    }

    flatten_levels <- function(x) {
      if (is.list(x) && length(x) == 1 && is.atomic(x[[1]])) return(as.character(x[[1]]))
      if (is.atomic(x)) return(as.character(x))
      as.character(unlist(x))
    }

    factor_names <- colnames(w_orig)
    if (is.null(factor_names)) {
      factor_names <- paste0("Factor", seq_len(ncol(w_orig)))
    }
    level_names <- lapply(names_list, flatten_levels)

    linkinv <- if (glm_family == "binomial") stats::plogis else function(x) x

    build_main_effects <- function(main_info, coef_vec, intercept, vcov) {
      if (is.null(main_info) || nrow(main_info) == 0) return(NULL)
      coef_vec <- to_numeric(coef_vec)
      n_main <- nrow(main_info)
      if (length(coef_vec) < n_main) return(NULL)
      coef_main <- coef_vec[seq_len(n_main)]
      base_pred <- if (is.na(intercept)) NA_real_ else linkinv(intercept)

      rows <- vector("list", length = sum(factor_levels))
      row_idx <- 1L
      for (d in seq_len(length(factor_levels))) {
        levels_d <- level_names[[d]]
        if (is.null(levels_d) || length(levels_d) != factor_levels[d]) {
          levels_d <- as.character(seq_len(factor_levels[d]))
        }
        for (l in seq_len(factor_levels[d])) {
          coef <- 0
          coef_se <- NA_real_
          is_baseline <- TRUE
          mi <- which(main_info$d == d & main_info$l == l)
          if (length(mi) > 0) {
            mi <- mi[1]
            coef_idx <- main_info$d_index[mi]
            if (!is.na(coef_idx) && coef_idx >= 1 && coef_idx <= length(coef_main)) {
              coef <- coef_main[coef_idx]
              is_baseline <- FALSE
              vcov_idx <- 1 + coef_idx
              if (!is.null(vcov) && length(dim(vcov)) == 2 &&
                  vcov_idx <= nrow(vcov)) {
                coef_se <- sqrt(vcov[vcov_idx, vcov_idx])
              }
            }
          }

          eta <- if (is.na(intercept)) NA_real_ else intercept + coef
          pred <- if (is.na(eta)) NA_real_ else linkinv(eta)
          delta <- if (is.na(pred) || is.na(base_pred)) NA_real_ else pred - base_pred
          odds_ratio <- if (glm_family == "binomial") exp(coef) else NA_real_

          rows[[row_idx]] <- data.frame(
            Factor = factor_names[d],
            Level = levels_d[l],
            Coef = coef,
            CoefSE = coef_se,
            Pred = pred,
            Delta = delta,
            OddsRatio = odds_ratio,
            IsBaseline = is_baseline,
            stringsAsFactors = FALSE
          )
          row_idx <- row_idx + 1L
        }
      }
      do.call(rbind, rows)
    }

    build_interactions <- function(interaction_info, coef_vec, n_main, top_n = 10L) {
      if (is.null(interaction_info) || nrow(interaction_info) == 0) return(NULL)
      coef_vec <- to_numeric(coef_vec)
      if (length(coef_vec) <= n_main) return(NULL)
      coef_inter <- coef_vec[(n_main + 1L):length(coef_vec)]
      n_inter <- min(nrow(interaction_info), length(coef_inter))
      if (n_inter <= 0) return(NULL)
      interaction_info <- interaction_info[seq_len(n_inter), , drop = FALSE]
      coef_inter <- coef_inter[seq_len(n_inter)]

      labels <- vapply(seq_len(n_inter), function(i) {
        d1 <- interaction_info$d[i]
        d2 <- interaction_info$dp[i]
        l1 <- interaction_info$l[i]
        l2 <- interaction_info$lp[i]
        f1 <- if (d1 <= length(factor_names)) factor_names[d1] else paste0("Factor", d1)
        f2 <- if (d2 <= length(factor_names)) factor_names[d2] else paste0("Factor", d2)
        lv1 <- if (!is.null(level_names[[d1]]) && length(level_names[[d1]]) >= l1) {
          level_names[[d1]][l1]
        } else {
          as.character(l1)
        }
        lv2 <- if (!is.null(level_names[[d2]]) && length(level_names[[d2]]) >= l2) {
          level_names[[d2]][l2]
        } else {
          as.character(l2)
        }
        sprintf("%s:%s x %s:%s", f1, lv1, f2, lv2)
      }, character(1))

      inter_df <- data.frame(
        Interaction = labels,
        Coef = coef_inter,
        AbsCoef = abs(coef_inter),
        stringsAsFactors = FALSE
      )
      inter_df <- inter_df[order(-inter_df$AbsCoef), , drop = FALSE]
      if (!is.null(top_n) && nrow(inter_df) > top_n) {
        inter_df <- inter_df[seq_len(top_n), , drop = FALSE]
      }
      inter_df$AbsCoef <- NULL
      inter_df
    }

    build_model_view <- function(suffix, stage, player, group_value) {
      mean_name <- paste0("my_mean_", suffix, "_jnp")
      if (!exists(mean_name, inherits = TRUE)) return(NULL)
      coef_vec <- get(mean_name, inherits = TRUE)
      main_info_name <- paste0("main_info_", suffix, "_jnp")
      inter_info_name <- paste0("interaction_info_", suffix, "_jnp")
      vcov_name <- paste0("vcov_OutcomeModel_", suffix, "_jnp")
      intercept_name <- paste0("EST_INTERCEPT_tf_", suffix, "_jnp")
      metrics_name <- paste0("fit_metrics_", suffix, "_jnp")

      main_info <- if (exists(main_info_name, inherits = TRUE)) {
        get(main_info_name, inherits = TRUE)
      } else {
        NULL
      }
      interaction_info <- if (exists(inter_info_name, inherits = TRUE)) {
        get(inter_info_name, inherits = TRUE)
      } else {
        NULL
      }
      vcov <- if (exists(vcov_name, inherits = TRUE)) {
        get(vcov_name, inherits = TRUE)
      } else {
        NULL
      }
      intercept <- if (exists(intercept_name, inherits = TRUE)) {
        to_scalar(get(intercept_name, inherits = TRUE))
      } else {
        NA_real_
      }
      fit_metrics <- if (exists(metrics_name, inherits = TRUE)) {
        get(metrics_name, inherits = TRUE)
      } else {
        NULL
      }
      baseline <- if (is.na(intercept)) NA_real_ else linkinv(intercept)
      n_main <- if (!is.null(main_info)) nrow(main_info) else 0L

      main_effects <- build_main_effects(main_info, coef_vec, intercept, vcov)
      top_interactions <- build_interactions(interaction_info, coef_vec, n_main)
      note <- NULL
      if (outcome_model_type != "glm" && (is.null(main_effects) || nrow(main_effects) == 0)) {
        note <- "Outcome model is non-linear; main-effect table not available."
      }

      list(
        stage = stage,
        player = player,
        group = group_value,
        outcome_model_type = outcome_model_type,
        glm_family = glm_family,
        link = ifelse(glm_family == "binomial", "logit", "identity"),
        intercept = intercept,
        baseline = baseline,
        fit_metrics = fit_metrics,
        main_effects = main_effects,
        top_interactions = top_interactions,
        note = note
      )
    }

    models <- list()
    if (isTRUE(adversarial)) {
      models[["ast_primary"]] <- build_model_view("ast0", "primary", "AST", GroupsPool[1])
      models[["ast_general"]] <- build_model_view("ast", "general", "AST", GroupsPool[1])
      models[["dag_primary"]] <- build_model_view("dag0", "primary", "DAG", GroupsPool[2])
      models[["dag_general"]] <- build_model_view("dag", "general", "DAG", GroupsPool[2])
    } else {
      models[["overall"]] <- build_model_view("ast", "single", "overall", NA)
    }
    models <- models[!vapply(models, is.null, logical(1))]
    list(
      metadata = list(
        outcome_model_type = outcome_model_type,
        glm_family = glm_family,
        holdout_level = ifelse(holdout_indicator == 1, "last_level", "none"),
        adversarial_model_strategy = adversarial_model_strategy
      ),
      models = models
    )
  })()

  get_neural_info <- function(name) {
    if (exists(name, inherits = TRUE)) {
      return(get(name, inherits = TRUE))
    }
    NULL
  }
  neural_model_info_out <- list(
    ast = get_neural_info("neural_model_info_ast_jnp"),
    ast0 = get_neural_info("neural_model_info_ast0_jnp"),
    dag = get_neural_info("neural_model_info_dag_jnp"),
    dag0 = get_neural_info("neural_model_info_dag0_jnp")
  )

  glm_feature_info_out <- NULL
  if (identical(tolower(as.character(outcome_model_type)), "glm")) {
    get_glm_feature_info <- function(suffix) {
      main_name <- paste0("main_info_", suffix, "_jnp")
      inter_name <- paste0("interaction_info_", suffix, "_jnp")
      if (!exists(main_name, inherits = TRUE)) {
        return(NULL)
      }
      main_info_use <- get(main_name, inherits = TRUE)
      if (is.null(main_info_use)) {
        return(NULL)
      }
      interaction_info_use <- if (exists(inter_name, inherits = TRUE)) {
        get(inter_name, inherits = TRUE)
      } else {
        data.frame()
      }
      if (is.null(interaction_info_use)) {
        interaction_info_use <- data.frame()
      }
      list(
        main_info = as.data.frame(main_info_use),
        interaction_info = as.data.frame(interaction_info_use)
      )
    }
    glm_feature_info_out <- list()
    for (suffix in c("ast", "dag", "ast0", "dag0")) {
      info <- get_glm_feature_info(suffix)
      if (!is.null(info)) {
        glm_feature_info_out[[suffix]] <- info
      }
    }
    if (!isTRUE(adversarial) && !is.null(glm_feature_info_out$ast)) {
      glm_feature_info_out$overall <- glm_feature_info_out$ast
    }
    if (!length(glm_feature_info_out)) {
      glm_feature_info_out <- NULL
    }
  }

  crossfit_q_result <- NULL
  if (isTRUE(crossfit_q)) {
    crossfit_q_result <- cs_crossfit_q_strategize(
      Y = Y,
      W = w_orig,
      X = X,
      lambda = lambda,
      varcov_cluster_variable = varcov_cluster_variable,
      competing_group_variable_respondent = competing_group_variable_respondent,
      competing_group_variable_candidate = competing_group_variable_candidate,
      competing_group_competition_variable_candidate = competing_group_competition_variable_candidate,
      competing_group_variable_respondent_proportions = competing_group_variable_respondent_proportions,
      pair_id = pair_id,
      respondent_id = respondent_id,
      respondent_task_id = respondent_task_id,
      profile_order = profile_order,
      p_list = p_list,
      slate_list = slate_list,
      K = K,
      nSGD = nSGD,
      diff = diff,
      adversarial = adversarial,
      adversarial_model_strategy = adversarial_model_strategy,
      include_stage_interactions = include_stage_interactions,
      partial_pooling = partial_pooling,
      partial_pooling_strength = partial_pooling_strength,
      use_regularization = use_regularization_ORIG,
      force_gaussian = force_gaussian,
      force_reinforce = force_reinforce,
      a_init_sd = a_init_sd,
      outcome_model_type = outcome_model_type,
      neural_mcmc_control = neural_mcmc_control,
      penalty_type = penalty_type,
      se_method = se_method,
      conda_env = conda_env,
      conda_env_required = conda_env_required,
      conf_level = conf_level,
      nFolds_glm = nFolds_glm,
      folds = folds,
      nMonte_adversarial = nMonte_adversarial,
      primary_pushforward = primary_pushforward,
      primary_strength = primary_strength,
      primary_n_entrants = primary_n_entrants,
      primary_n_field = primary_n_field,
      nMonte_Qglm = nMonte_Qglm,
      learning_rate_max = learning_rate_max,
      temperature = temperature,
      save_outcome_model = save_outcome_model,
      presaved_outcome_model = presaved_outcome_model,
      outcome_model_key = outcome_model_key,
      use_optax = use_optax,
      optim_type = optim_type,
      optimism = optimism,
      optimism_coef = optimism_coef,
      rain_lambda = rain_lambda,
      rain_gamma = rain_gamma,
      rain_L = rain_L,
      rain_eta = rain_eta,
      rain_variant = rain_variant,
      rain_output = rain_output,
      control = crossfit_q_control
    )
  }
  
  message("strategize() call has finished...\n-------------")
  result_out <- list(   "correctness_contract" = cs_correctness_contract(),
                  "glm_family" = glm_family,
                  "pi_star_point" = pi_star_list,
                  "pi_star_se" = pi_star_se_list,
                  
                  "Q_point" = q_star,
                  "Q_se"= q_star_se,
                  "Q_point_mEst" = q_star,
                  "Q_se_mEst"= q_star_se,

                  "Q_point_in_sample" = q_star,
                  "Q_reference_in_sample" = q_reference_in_sample,
                  "Q_gain_in_sample" = q_gain_in_sample,

                  "pi_star_vec" = pi_star_numeric,
                  "pi_star_red_ast" = pi_star_red_ast,
                  "pi_star_red_dag" = pi_star_red_dag,
                  "factor_levels" = factor_levels,
                  "pi_star_se_vec" = pi_star_se,
                  "pi_star_ave" = pi_star_ave,
                  "q_ave" = q_ave,
                  "q_dag_ave" = q_dag_ave,
                  "pi_star_lb" = lowerList,
                  "pi_star_ub" = upperList,
                  "penalty_type" = penalty_type,
                  "lambda" = lambda,
                  "p_vec_full" = p_vec_full,
                  "regularization_adjust_hash" = regularization_adjust_hash,
                  "p_list" = p_list,
                  "slate_list" = slate_list, 
                  "ParameterizationType" = strenv$ParameterizationType, 

                  # reconstruct q info
                  "QFXN" = QFXN,

                  'p_vec_full_ast_jnp' = p_vec_full_ast_jnp,
                  'p_vec_full_dag_jnp' = p_vec_full_dag_jnp,
                  'pi_star_ast_vec_jnp' = pi_star_vec_jnp,
                  'pi_star_dag_vec_jnp' = pi_star_dag_vec_jnp,
                  "est_intercept_jnp" = strenv$jnp$array(EST_INTERCEPT_tf),
                  "est_coefficients_jnp" = strenv$jnp$array(EST_COEFFICIENTS_tf),

                  "vcov_outcome_model" = vcov_OutcomeModel,
                  "vcov_outcome_model_concat" = vcov_OutcomeModel_concat,
                  "vcov_outcome_model_blocks" = vcov_OutcomeModel_blocks,
                  "jacobian_mat" = jacobian_mat, 
                  "optim_type" = optim_type,
                  "optimism" = optimism,
                  "optimism_coef" = optimism_coef,
                  "force_gaussian" = force_gaussian,
                  "force_reinforce" = force_reinforce,
                  "used_regularization" = UsedRegularization,
                  "estimation_type" = "TwoStep",
                  "gather_fxn" = gather_fxn, 
                  "a_i_ast" = a_i_ast_optimized,
                  "a_i_dag" = a_i_dag_optimized,
                  
                  "d_locator" = d_locator,  
                  "d_locator_use" = strenv$d_locator_use, 
                  "main_comp_mat" = main_comp_mat,
                  "shadow_comp_mat" = shadow_comp_mat, 
                  "getQPiStar_gd" = getQPiStar_gd, 
                  "FullGetQStar_" = FullGetQStar_, 
                  "dQ_da_dag" = dQ_da_dag, 
                  "dQ_da_ast" = dQ_da_ast, 
                  "REGRESSION_PARAMETERS_ast" = REGRESSION_PARAMS_jax_ast_jnp,
                  "REGRESSION_PARAMETERS_dag" = REGRESSION_PARAMS_jax_dag_jnp,
                  "REGRESSION_PARAMETERS_ast0"= REGRESSION_PARAMS_jax_ast0_jnp,
                  "REGRESSION_PARAMETERS_dag0"= REGRESSION_PARAMS_jax_dag0_jnp,
                  "P_VEC_FULL_ast" = p_vec_full_ast_jnp,
                  "P_VEC_FULL_dag" = p_vec_full_dag_jnp,
                  "SLATE_VEC_ast"  = SLATE_VEC_ast_jnp,
                  "SLATE_VEC_dag"  = SLATE_VEC_dag_jnp,
                  
                  "temperature" = temperature_effective, 
                  "primary_strength" = primary_strength,
                  "primary_n_entrants" = primary_n_entrants,
                  "primary_n_field" = primary_n_field,
                  "adversarial_model_strategy" = adversarial_model_strategy,
                  "AstProp" = strenv$AstProp,   
                  "DagProp" = strenv$DagProp,   
                  "strenv" = strenv,
                  ".policy_eval_state" = cs_policy_eval_state(),
                  "policy_control" = policy_control[c("loop", "trace", "remat", "se_chunk_size", "reuse_outcomes")],
                  "Y_models" = list(
                    "my_model_ast_jnp"  = my_model_ast_jnp,
                    "my_model_ast0_jnp" = my_model_ast0_jnp,
                    "my_model_dag_jnp"  = my_model_dag_jnp,
                    "my_model_dag0_jnp" = my_model_dag0_jnp
                    ),
                  
                  "outcome_model_view" = outcome_model_view,
                  "glm_feature_info" = glm_feature_info_out,
                  "neural_model_info" = neural_model_info_out,

                  # Hessian functions for equilibrium geometry analysis
                  "d2Q_da2_ast" = d2Q_da2_ast,
                  "d2Q_da2_dag" = d2Q_da2_dag,
                  "hessian_available" = hessian_available,
                  "hessian_skipped_reason" = hessian_skipped_reason,
                  "n_params_per_player" = n_params_per_player,

                  # Convergence history for diagnostics
                  "convergence_history" = tryCatch({
                    list(
                      "grad_ast" = cs_policy_numeric_history(strenv$grad_mag_ast_vec),
                      "grad_dag" = cs_policy_numeric_history(strenv$grad_mag_dag_vec),
                      "loss_ast" = cs_policy_numeric_history(strenv$loss_ast_vec),
                      "loss_dag" = cs_policy_numeric_history(strenv$loss_dag_vec),
                      "inv_lr_ast" = cs_policy_numeric_history(strenv$inv_learning_rate_ast_vec),
                      "inv_lr_dag" = cs_policy_numeric_history(strenv$inv_learning_rate_dag_vec),
                      # objective_gradient_mode records the estimator used for
                      # the optimization objective. The REINFORCE fields are
                      # optimizer diagnostics: EMA baselines, reward moments,
                      # and counts of non-finite score-gradient steps.
                      "objective_gradient_mode" = if (!is.null(strenv$objective_gradient_mode)) {
                        strenv$objective_gradient_mode
                      } else {
                        "pathwise"
                      },
                      "reinforce_baseline_ast" = if (!is.null(strenv$reinforce_baseline_ast_vec)) {
                        cs_policy_numeric_history(strenv$reinforce_baseline_ast_vec)
                      } else {
                        rep(NA_real_, nSGD)
                      },
                      "reinforce_baseline_dag" = if (!is.null(strenv$reinforce_baseline_dag_vec)) {
                        cs_policy_numeric_history(strenv$reinforce_baseline_dag_vec)
                      } else {
                        rep(NA_real_, nSGD)
                      },
                      "reinforce_reward_mean_ast" = if (!is.null(strenv$reinforce_reward_mean_ast_vec)) {
                        cs_policy_numeric_history(strenv$reinforce_reward_mean_ast_vec)
                      } else {
                        rep(NA_real_, nSGD)
                      },
                      "reinforce_reward_mean_dag" = if (!is.null(strenv$reinforce_reward_mean_dag_vec)) {
                        cs_policy_numeric_history(strenv$reinforce_reward_mean_dag_vec)
                      } else {
                        rep(NA_real_, nSGD)
                      },
                      "reinforce_reward_var_ast" = if (!is.null(strenv$reinforce_reward_var_ast_vec)) {
                        cs_policy_numeric_history(strenv$reinforce_reward_var_ast_vec)
                      } else {
                        rep(NA_real_, nSGD)
                      },
                      "reinforce_reward_var_dag" = if (!is.null(strenv$reinforce_reward_var_dag_vec)) {
                        cs_policy_numeric_history(strenv$reinforce_reward_var_dag_vec)
                      } else {
                        rep(NA_real_, nSGD)
                      },
                      "reinforce_nonfinite_ast_steps" = if (!is.null(strenv$reinforce_nonfinite_ast_steps)) {
                        as.integer(strenv$reinforce_nonfinite_ast_steps)
                      } else {
                        0L
                      },
                      "reinforce_nonfinite_dag_steps" = if (!is.null(strenv$reinforce_nonfinite_dag_steps)) {
                        as.integer(strenv$reinforce_nonfinite_dag_steps)
                      } else {
                        0L
                      },
                      "nSGD" = nSGD,
                      "adversarial" = adversarial,
                      "primary_pushforward" = primary_pushforward,
                      "primary_strength" = primary_strength,
                      "primary_n_entrants" = primary_n_entrants,
                      "primary_n_field" = primary_n_field,
                      "adversarial_model_strategy" = adversarial_model_strategy,
                      "optimism" = optimism,
                      "optimism_coef" = optimism_coef,
                      "rain_lambda_base" = rain_lambda,
                      "rain_gamma" = rain_gamma,
                      "rain_L" = rain_L,
                      "rain_eta" = rain_eta,
                      "rain_variant" = rain_variant,
                      "rain_output" = rain_output,
                      "rain_lambda" = if (!is.null(strenv$rain_lambda_vec)) {
                        cs_policy_numeric_history(strenv$rain_lambda_vec)
                      } else {
                        rep(NA_real_, nSGD)
                      },
                      "rain_lambda_sum" = if (!is.null(strenv$rain_lambda_sum_vec)) {
                        cs_policy_numeric_history(strenv$rain_lambda_sum_vec)
                      } else {
                        rep(NA_real_, nSGD)
                      },
                      "rain_stage_idx" = if (!is.null(strenv$rain_stage_idx)) {
                        strenv$rain_stage_idx
                      } else {
                        rep(NA_integer_, nSGD)
                      },
                      "rain_anchor_bar_norm_ast" = if (!is.null(strenv$rain_anchor_bar_norm_ast)) {
                        cs_policy_numeric_history(strenv$rain_anchor_bar_norm_ast)
                      } else {
                        rep(NA_real_, nSGD)
                      },
                      "rain_anchor_bar_norm_dag" = if (!is.null(strenv$rain_anchor_bar_norm_dag)) {
                        cs_policy_numeric_history(strenv$rain_anchor_bar_norm_dag)
                      } else {
                        rep(NA_real_, nSGD)
                      }
                    )
                  }, error = function(e) {
                    # Fallback if conversion fails entirely
                    list(
                      "grad_ast" = rep(NA_real_, nSGD),
                      "grad_dag" = rep(NA_real_, nSGD),
                      "loss_ast" = rep(NA_real_, nSGD),
                      "loss_dag" = rep(NA_real_, nSGD),
                      "inv_lr_ast" = rep(NA_real_, nSGD),
                      "inv_lr_dag" = rep(NA_real_, nSGD),
                      "objective_gradient_mode" = "pathwise",
                      "reinforce_baseline_ast" = rep(NA_real_, nSGD),
                      "reinforce_baseline_dag" = rep(NA_real_, nSGD),
                      "reinforce_reward_mean_ast" = rep(NA_real_, nSGD),
                      "reinforce_reward_mean_dag" = rep(NA_real_, nSGD),
                      "reinforce_reward_var_ast" = rep(NA_real_, nSGD),
                      "reinforce_reward_var_dag" = rep(NA_real_, nSGD),
                      "reinforce_nonfinite_ast_steps" = 0L,
                      "reinforce_nonfinite_dag_steps" = 0L,
                      "nSGD" = nSGD,
                      "adversarial" = adversarial,
                      "primary_pushforward" = primary_pushforward,
                      "primary_strength" = primary_strength,
                      "primary_n_entrants" = primary_n_entrants,
                      "primary_n_field" = primary_n_field,
                      "adversarial_model_strategy" = adversarial_model_strategy,
                      "optimism" = optimism,
                      "optimism_coef" = optimism_coef,
                      "rain_lambda_base" = rain_lambda,
                      "rain_gamma" = rain_gamma,
                      "rain_L" = rain_L,
                      "rain_eta" = rain_eta,
                      "rain_variant" = rain_variant,
                      "rain_output" = rain_output,
                      "rain_lambda" = rep(NA_real_, nSGD),
                      "rain_lambda_sum" = rep(NA_real_, nSGD),
                      "rain_stage_idx" = rep(NA_integer_, nSGD),
                      "rain_anchor_bar_norm_ast" = rep(NA_real_, nSGD),
                      "rain_anchor_bar_norm_dag" = rep(NA_real_, nSGD)
                    )
                  })
                  )  # end output list

  if (K > 1L && !isTRUE(adversarial) && exists("factorhet_cache", inherits = TRUE)) {
    factorhet_cache_out <- get("factorhet_cache", inherits = TRUE)
    coefficient_matrix <- factorhet_cache_out$my_mean_full
    if (!is.null(coefficient_matrix)) {
      coefficient_matrix <- as.matrix(coefficient_matrix)
      cluster_names <- paste0("k", seq_len(ncol(coefficient_matrix)))
      cluster_params <- lapply(seq_len(ncol(coefficient_matrix)), function(k_cluster) {
        list(
          intercept = as.numeric(coefficient_matrix[1L, k_cluster]),
          beta = as.numeric(coefficient_matrix[-1L, k_cluster])
        )
      })
      names(cluster_params) <- cluster_names
      result_out$heterogeneity_info <- list(
        K = as.integer(K),
        cluster_names = cluster_names,
        model_type = "FactorHet_mbo",
        membership_type = "posterior_predictive",
        factorhet_model = factorhet_cache_out$my_model,
        posterior = if (!is.null(factorhet_cache_out$my_model)) {
          factorhet_cache_out$my_model$posterior
        } else {
          NULL
        },
        coefficient_matrix = coefficient_matrix,
        cluster_params = cluster_params,
        moderator_columns = factorhet_cache_out$moderator_columns,
        dropped_moderator_columns = factorhet_cache_out$dropped_moderator_columns
      )
      result_out$outcome_model_view$metadata$K <- as.integer(K)
      result_out$outcome_model_view$metadata$heterogeneity_model <- "FactorHet_mbo"
    }
  }

  if (!is.null(crossfit_q_result)) {
    result_out$Q_crossfit <- crossfit_q_result$Q_crossfit
    result_out$Q_reference_crossfit <- crossfit_q_result$Q_reference_crossfit
    result_out$Q_gain_crossfit <- crossfit_q_result$Q_gain_crossfit
    result_out$Q_crossfit_info <- crossfit_q_result
    result_out$Q_policy_benchmark_info <- crossfit_q_result$policy_benchmark
  }
  return(result_out)
}
