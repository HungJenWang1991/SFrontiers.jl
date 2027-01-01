# Copyright (C) 2025 Hung-Jen Wang
# SPDX-License-Identifier: GPL-3.0-or-later

# sf_accuracy.jl
# Accuracy diagnostics of simulated likelihoods. The integration check: after an MCI or MSLE fit, the simulated
# log-likelihood is evaluated again at the estimate with four times the draws, and the one-step parameter shift
# −V·(g_4S − g_S) that the larger draw set implies is expressed in standard errors. Each part reads OK, CAUTION or
# FAIL against thresholds that are heuristics. The check runs once after the fit and does not re-estimate; by
# default (:when_flagged) only when a detector flags the fit, with `true` after every fit, and not with `false`. The
# detectors, evaluated at the estimate of every MCI and MSLE fit: the shape-range check (the estimated shape of
# MCI Gamma, Weibull and Lomax fits, under every transformation rule, and of MSLE Weibull and Lomax fits, against the
# thresholds of SF_SHAPE_RANGES), the near-degeneracy check (the ratio μ/σᵤ of the truncated normal and exp(μ/2)/σ of the
# lognormal of MCI fits, under every transformation rule, against c·√S; SF_CORNER_RANGES) and the effective
# sample size of the JLMS/BC weights (an observation below 10; cross-sectional MCI and MSLE fits).
# sf_accuracy_after_fit runs the check when it is due, forms the verdict stored in the result field `accuracy` and
# prints one message for each detector that fires, which states the check's verdict and says what the user can try
# (the effective sample size prints none when the check reads OK), or a warning when the check reads CAUTION or
# FAIL and no detector fired. With `shape_warning = false` a fit prints only the effective-sample-size message; the
# verdicts are stored either way. sf_warn_lomax_mean prints the warning for Lomax marginal effects that are NaN
# where the mean does not exist. sf_copula_boundary and sf_copula_table_note name the copulas whose independence
# lies on the boundary of the parameter space, for lrtest and for the note under the copula table of a fit. Loaded
# before the backends.

module SFAccuracy

using ForwardDiff: ForwardDiff
using ..SFRedflag: sf_fatal_error, sf_out_of_memory
using ..SFDraws: sf_halton_period
using Printf: @sprintf

export SF_INTEGRATION_DEFAULTS, sf_integration_settings, sf_integration_runs, sf_integration_unavailable,
       sf_integration_verdict, sf_run_integration_check, sf_integration_line, sf_loglik_change_text
export SF_SHAPE_RANGES, sf_shape_entry, sf_values_below, sf_print_warning, sf_print_note, sf_shape_check
export SF_CORNER_RANGES, sf_corner_entry, sf_corner_check
export SF_ESS_MIN, SF_MSLE_ESS_DETECTOR, sf_ess_low, sf_ess_check, sf_ess_remedy
export sf_shape_detector, sf_corner_detector, sf_ess_detector
export sf_accuracy_verdict, sf_accuracy_exact, sf_accuracy_messages, sf_print_accuracy, sf_accuracy_after_fit
export sf_warn_lomax_mean, sf_copula_boundary, sf_copula_table_note

"""
The default thresholds of the integration check: CAUTION from a change of 0.1 and FAIL from a change of 1 in
the sample log-likelihood (`ll_caution`, `ll_fail`), CAUTION from 0.1 and FAIL from 0.5 standard errors for
the largest one-step parameter shift (`shift_caution`, `shift_fail`). They are heuristics.
"""
const SF_INTEGRATION_DEFAULTS = (ll_caution = 0.1, ll_fail = 1.0, shift_caution = 0.1, shift_fail = 0.5)

"""
    sf_integration_settings(x) -> Union{Nothing, NamedTuple}

The thresholds of the integration check from the `integration_check` option: `false` gives `nothing` (the
check does not run); `:when_flagged`, the default (the check runs only when the fit is flagged), and `true` give
`SF_INTEGRATION_DEFAULTS`; a NamedTuple with any of `ll_caution`, `ll_fail`, `shift_caution`, `shift_fail`
replaces those defaults (as Float64). Each value must be finite and positive, and each CAUTION threshold below
its FAIL threshold. Anything else is an `ArgumentError`. When the check runs: `sf_integration_runs`.
"""
function sf_integration_settings(x)
    x === false && return nothing
    (x === true || x === :when_flagged) && return SF_INTEGRATION_DEFAULTS
    x isa NamedTuple || throw(ArgumentError("`integration_check` must be true, false, :when_flagged, or a " *
                                            "NamedTuple with any of ll_caution, ll_fail, shift_caution, " *
                                            "shift_fail."))
    for (k, v) in pairs(x)
        haskey(SF_INTEGRATION_DEFAULTS, k) ||
            throw(ArgumentError("`integration_check` has the unknown key $k; the keys are ll_caution, " *
                                "ll_fail, shift_caution, shift_fail."))
        (v isa Real && isfinite(v) && v > 0) ||
            throw(ArgumentError("the `integration_check` thresholds must be finite and positive; got $k = $v."))
    end
    s = map(Float64, merge(SF_INTEGRATION_DEFAULTS, x))
    s.ll_caution < s.ll_fail ||
        throw(ArgumentError("`integration_check`: ll_caution must be below ll_fail; got " *
                            "$(s.ll_caution) and $(s.ll_fail)."))
    s.shift_caution < s.shift_fail ||
        throw(ArgumentError("`integration_check`: shift_caution must be below shift_fail; got " *
                            "$(s.shift_caution) and $(s.shift_fail)."))
    return s
end

"""
    sf_integration_runs(x, flagged::Bool) -> Bool

Whether the integration check runs after a fit with the `integration_check` option `x` (one that
`sf_integration_settings` accepts): never for `false`; for `:when_flagged` only when a detector fired
(`flagged`); always for `true` and for a NamedTuple of thresholds.
"""
sf_integration_runs(x, flagged::Bool) = x !== false && (x !== :when_flagged || flagged)

"""
    sf_integration_unavailable(method, N) -> Union{Nothing, String}

Why the integration check cannot run for a fit of `N` observations with the method settings `method` (the
fields `draws`, `multiRand`, `n_draws`, `recycling` and `halton_legacy` of an MCI, MSLE or panel method), or
`nothing` when it can. The check's 4 × `n_draws` draws are those a fit with `n_draws = 4 × n_draws` and the
same settings would use. They do not exist when the fit used user-supplied draws, or when its recycled Halton
sequence (the `recycling` option, or the deprecated `distinct_Halton_length`) has fewer than 4 × `n_draws`
points. Shared draws (`multiRand = false`) always have them.
"""
function sf_integration_unavailable(method, N::Integer)
    method.draws !== nothing && return "the fit used user-supplied draws"
    method.multiRand || return nothing
    try
        sf_halton_period(N, 4 * method.n_draws; recycling = method.recycling, legacy = method.halton_legacy)
    catch err
        err isa ArgumentError || rethrow()
        return "the fit's recycled Halton sequence has fewer than 4 × n_draws points"
    end
    return nothing
end

# The order of the verdicts: the status of the check is the worse of its two parts.
_sf_verdict_rank(v::Symbol) = v === :FAIL ? 2 : v === :CAUTION ? 1 : 0

"""
    sf_integration_verdict(; ll, ll_check, n_obs, S, S4, V, se, hessian_flag, g_diff, theta, names,
                           thresholds, seconds) -> NamedTuple

The result of the integration check from its inputs; no likelihood is evaluated here. `ll` and `ll_check` are
the sample log-likelihoods at the estimate with the fit's `S` draws and with `S4` draws; `V`, `se` and
`hessian_flag` are the fit's variance matrix, standard errors and Hessian status (`sf_classify_hessian`);
`g_diff` is the gradient of the negative log-likelihood with `S4` draws minus that with `S` draws, or
`nothing`; `theta` is the estimate, `names` are the parameter names and `thresholds` the settings of
`sf_integration_settings`.

The change Δ = `ll_check − ll` reads FAIL when it is not finite or |Δ| ≥ `ll_fail`, CAUTION when
|Δ| ≥ `ll_caution`, and OK otherwise. The one-step shift −V·`g_diff`, divided by the standard errors, reads
FAIL when its largest absolute entry is not finite or at least `shift_fail`, CAUTION when it is at least
`shift_caution`, and OK otherwise; `max_shift_param` names the parameter of that entry,
`max_shift_estimate` is its value in `theta` and `max_shift_onestep` that value plus its shift. The shift
is not computed when the variance matrix is not usable (`hessian_flag` 1 or 2) or when the log-likelihood
or the gradient with `S4` draws is not finite; the status then rests on Δ alone, `shift_note` says why,
and `max_shift_param` is "" and the two values NaN. Otherwise the status is the worse of the two parts.
"""
function sf_integration_verdict(; ll, ll_check, n_obs, S, S4, V, se, hessian_flag, g_diff, theta, names,
                                thresholds, seconds)
    Δ = Float64(ll_check) - Float64(ll)
    ll_verdict = (!isfinite(Δ) || abs(Δ) >= thresholds.ll_fail) ? :FAIL :
                 abs(Δ) >= thresholds.ll_caution ? :CAUTION : :OK
    note = if hessian_flag == 1 && !all(isfinite, V)
        "the variance matrix could not be computed or inverted (see redflag)"
    elseif hessian_flag == 2
        "some standard errors are NaN (see redflag)"
    elseif hessian_flag == 1
        "the variance matrix is not positive definite (see redflag)"
    elseif !isfinite(ll_check)
        "the log-likelihood with $S4 draws is not finite"
    elseif g_diff === nothing || !all(isfinite, g_diff)
        "the gradient with $S4 draws is not finite"
    else
        ""
    end
    shift_available = isempty(note)
    if shift_available
        shift = Vector{Float64}(-(V * g_diff))
        shift_se = Vector{Float64}(shift ./ se)
        m = argmax(abs.(shift_se))
        max_shift_se = abs(shift_se[m])
        max_shift_param = String(names[m])
        max_shift_estimate = Float64(theta[m])
        max_shift_onestep = max_shift_estimate + shift[m]
        shift_verdict = (!isfinite(max_shift_se) || max_shift_se >= thresholds.shift_fail) ? :FAIL :
                        max_shift_se >= thresholds.shift_caution ? :CAUTION : :OK
        status = _sf_verdict_rank(shift_verdict) > _sf_verdict_rank(ll_verdict) ? shift_verdict : ll_verdict
    else
        shift = nothing
        shift_se = nothing
        max_shift_se = NaN
        max_shift_param = ""
        max_shift_estimate = NaN
        max_shift_onestep = NaN
        shift_verdict = nothing
        status = ll_verdict
    end
    return (status = status, reason = "", n_draws = Int(S), n_draws_check = Int(S4), loglik = Float64(ll),
            loglik_check = Float64(ll_check), delta_loglik = Δ, delta_loglik_per_obs = Δ / n_obs,
            ll_verdict = ll_verdict, shift_available = shift_available, shift_note = note, shift = shift,
            shift_se = shift_se, max_shift_se = max_shift_se, max_shift_param = max_shift_param,
            max_shift_estimate = max_shift_estimate, max_shift_onestep = max_shift_onestep,
            shift_verdict = shift_verdict, thresholds = thresholds, seconds = Float64(seconds))
end

# The result when the check cannot run (`:not_available`) or stops on an error (`:error`): the fields of a
# verdict, with the reason in `reason` and in `shift_note`.
function _sf_integration_missing(status::Symbol, reason::AbstractString; ll, S, thresholds, seconds)
    return (status = status, reason = String(reason), n_draws = Int(S), n_draws_check = 4 * Int(S),
            loglik = Float64(ll), loglik_check = NaN, delta_loglik = NaN, delta_loglik_per_obs = NaN,
            ll_verdict = nothing, shift_available = false, shift_note = String(reason), shift = nothing,
            shift_se = nothing, max_shift_se = NaN, max_shift_param = "", max_shift_estimate = NaN,
            max_shift_onestep = NaN, shift_verdict = nothing, thresholds = thresholds,
            seconds = Float64(seconds))
end

"""
    sf_run_integration_check(settings; S, n_obs, ll, theta, nll_S, build_nll_4S, V, se, hessian_flag, names,
                             unavailable) -> NamedTuple

The integration check of a fit, run once after its variance step. `settings` are the thresholds
(`sf_integration_settings`); `S` is the fit's number of draws per observation and `n_obs` its number of
observations; `ll` is the log-likelihood at the estimate `theta` and `nll_S` the fit's negative
log-likelihood. `build_nll_4S()` returns the negative log-likelihood with 4S draws, the draws a fit with
`n_draws = 4S` and the same settings would use; it is called once, and the draws it generates live only in
this call. `V`, `se` and `hessian_flag` come from the fit's variance step, `names` are the parameter names,
and `unavailable` is `nothing` or the reason the check cannot run (`sf_integration_unavailable`).

The gradients behind the shift are computed only when the variance matrix and the standard errors are usable
and the log-likelihood with 4S draws is finite; `sf_integration_verdict` gives the result. When the check
cannot run, or the log-likelihood at the estimate is not finite, the status is `:not_available`. An
out-of-memory error inside the check prints one red line and also gives `:not_available`; any other error
prints one red line and gives `:error`, with the error as the reason. Ctrl-C and a stack overflow stop the
work.
"""
function sf_run_integration_check(settings::NamedTuple; S::Integer, n_obs::Integer, ll::Real,
                                  theta::AbstractVector, nll_S, build_nll_4S, V::AbstractMatrix,
                                  se::AbstractVector, hessian_flag::Integer, names::AbstractVector,
                                  unavailable)
    t0 = time()
    unavailable === nothing ||
        return _sf_integration_missing(:not_available, unavailable; ll = ll, S = S, thresholds = settings,
                                       seconds = time() - t0)
    isfinite(ll) ||
        return _sf_integration_missing(:not_available, "the log-likelihood at the estimate is not finite";
                                       ll = ll, S = S, thresholds = settings, seconds = time() - t0)
    try
        nll4 = build_nll_4S()
        ll4 = -Float64(nll4(theta))
        usable = hessian_flag == 0 && all(isfinite, V) && all(s -> isfinite(s) && s > 0, se) && isfinite(ll4)
        g_diff = usable ? ForwardDiff.gradient(nll4, theta) .- ForwardDiff.gradient(nll_S, theta) : nothing
        return sf_integration_verdict(; ll = ll, ll_check = ll4, n_obs = n_obs, S = S, S4 = 4 * S, V = V,
                                      se = se, hessian_flag = hessian_flag, g_diff = g_diff, theta = theta,
                                      names = names, thresholds = settings, seconds = time() - t0)
    catch err
        sf_fatal_error(err) && !sf_out_of_memory(err) && rethrow()
        if sf_out_of_memory(err)
            reason = "out of memory: lower n_draws or raise chunks"
            printstyled("The integration check could not be completed ($(reason)).\n"; color = :red)
            return _sf_integration_missing(:not_available, reason; ll = ll, S = S, thresholds = settings,
                                           seconds = time() - t0)
        end
        txt = try                             # the error on one line; its type if it cannot be printed
            first(replace(sprint(showerror, err), r"\s+" => " "), 300)
        catch e
            sf_fatal_error(e) && rethrow()
            string(typeof(err))
        end
        printstyled("The integration check could not be completed ($(txt)).\n"; color = :red)
        return _sf_integration_missing(:error, txt; ll = ll, S = S, thresholds = settings,
                                       seconds = time() - t0)
    end
end

"""
    sf_loglik_change_text(x::Real) -> String

The change of the log-likelihood from S to 4S draws as the check's line in the results table, the warning on the
check alone and the `simulation` line and warnings of `lrtest` and `sf_vs_ols` print it: below 100 in absolute
value with four decimals (0.0007, -0.0383, 1.2234); from 100 on with six significant digits (123.457, -3362.12,
1.63981e12), rounded in decimal ("%.5e"), so that the shortest form of the rounded value has no binary
remainder. A value that is not finite prints as it is. The stored value is not rounded.
"""
sf_loglik_change_text(x::Real) = (isfinite(x) && abs(x) >= 100) ? string(parse(Float64, @sprintf("%.5e", x))) :
                                                                 string(round(x; digits = 4))

"""
    sf_integration_line(ic) -> String

The text that the results table prints after "Integration check: " for the result `ic` of the integration
check. The change of the log-likelihood prints as `sf_loglik_change_text` gives it. When the shift is computed,
the text ends with the largest shift in standard errors and the parameter it belongs to, with that parameter's
estimate and its value after the shift in the four decimals of the table's Coef. column, for example
"largest shift: 0.18 SE, x1 from 0.9120 to 0.9053".
"""
function sf_integration_line(ic)
    ic.status === :not_available && return "not available ($(ic.reason))"
    ic.status === :error && return "error ($(ic.reason))"
    S, S4 = ic.n_draws, ic.n_draws_check
    Δ = sf_loglik_change_text(ic.delta_loglik)
    ic.shift_available ||
        return "$(ic.status), log-likelihood only (log-likelihood change from $S to $S4 draws: $Δ; " *
               "shift not computed: $(ic.shift_note))"
    return "$(ic.status) (log-likelihood change from $S to $S4 draws: $Δ; largest shift: " *
           "$(round(ic.max_shift_se; digits = 2)) SE, $(ic.max_shift_param) from " *
           "$(@sprintf("%.4f", ic.max_shift_estimate)) to $(@sprintf("%.4f", ic.max_shift_onestep)))"
end

# Shape ranges where MCI (and MSLE at the default draws, for the Weibull and the Lomax) may be less accurate: below the
# threshold, the simulated log-likelihood of a sample of 500 observations at the default 4,096 draws can lie
# more than 1 nat from the exact value (manual: "Shape ranges where MCI may be less accurate"). An MCI row
# applies under every transformation rule: the spike near zero and the heavy tail belong to the distribution, so
# a small shape is hard to simulate under every rule, and the rule decides only how small it has to be. The
# thresholds were found under :expo_rule for the Gamma and the Weibull and under :logistic_1_rule for the
# Lomax; :logistic_2_rule copes with smaller shapes, so a fit under it is often accurate below them, which the
# integration check then shows. The Gamma and Weibull thresholds leave out the samples with an
# observation beyond the reach of the draws. MSLE has the same threshold for the Weibull, whose small shapes
# give a heavy tail as well. For MSLE and the Lomax no shape up to 100 kept every sample
# within 1 nat at 4,096 draws; its threshold is the one found at 8,192 draws.
const SF_SHAPE_RANGES = (
    (method = :MCI,  family = :Gamma,   parameter = :k,     threshold = 0.6),
    (method = :MCI,  family = :Weibull, parameter = :k,     threshold = 1.0),
    (method = :MCI,  family = :Lomax,   parameter = :alpha, threshold = 3.0),
    (method = :MSLE, family = :Weibull, parameter = :k,     threshold = 1.0),
    (method = :MSLE, family = :Lomax,   parameter = :alpha, threshold = 30.0),
)

"""
    sf_shape_entry(method::Symbol, family::Symbol, rule) -> Union{Nothing, NamedTuple}

The row of `SF_SHAPE_RANGES` for `method` and `family` with the transformation rule `rule` of the fit (`nothing`
for MSLE) in the field `rule`: `(method, family, parameter, rule, threshold)`, or `nothing` when the table has no
such row. An MCI row applies under every rule, with the same threshold.
"""
function sf_shape_entry(method::Symbol, family::Symbol, rule)
    for row in SF_SHAPE_RANGES
        row.method === method && row.family === family &&
            return (method = method, family = family, parameter = row.parameter, rule = rule,
                    threshold = row.threshold)
    end
    return nothing
end

"""
    sf_values_below(values, threshold) -> NamedTuple

`(n_below, n, share, min_value)` for a number or a vector of `values`: how many lie below `threshold`, out of
how many, their share, and the smallest value (as Float64).
"""
sf_values_below(v::Real, threshold) =
    (n_below = Int(v < threshold), n = 1, share = Float64(v < threshold), min_value = Float64(v))
function sf_values_below(values::AbstractVector, threshold)
    n_below = count(<(threshold), values)
    n = length(values)
    return (n_below = n_below, n = n, share = n_below / n, min_value = Float64(minimum(values)))
end

"""
    sf_print_warning(text::AbstractString)

Print the warning `text`, which begins with "Warning", in yellow on a line of its own, whatever `show_table`
and `verbose` are.
"""
sf_print_warning(text::AbstractString) = printstyled(text, "\n"; color = :yellow)

# A value below the threshold `t`, with three significant digits, or with as many more as it takes to print
# it below `t` (0.5996 prints as 0.5996, not 0.6, under a threshold of 0.6).
function _sf_below_text(v::Real, t)
    d = 3
    while d < 17 && round(v; sigdigits = d) >= t
        d += 1
    end
    return string(round(v; sigdigits = d))
end

# The share of the observations below the threshold, in percent with one decimal; a share that would print
# as 0.0% or 100.0% while some but not all observations lie below prints as "<0.1%" or ">99.9%".
function _sf_share_text(vb)
    p = round(100 * vb.share; digits = 1)
    if 0 < vb.n_below < vb.n
        p == 0.0 && return "<0.1%"
        p == 100.0 && return ">99.9%"
    end
    return "$(p)%"
end

# The value clause of a shape-range warning, after the parameter's name: "= 0.42 is below the threshold of
# 0.6" when there is one value (or all are equal), otherwise the count below the threshold, its share and
# the smallest value.
function _sf_shape_clause(vb, all_equal::Bool, t)
    (vb.n == 1 || all_equal) && return "= $(_sf_below_text(vb.min_value, t)) is below the threshold of $(t)"
    return "is below the threshold of $(t) for $(vb.n_below) of $(vb.n) observations " *
           "($(_sf_share_text(vb)); smallest $(_sf_below_text(vb.min_value, t)))"
end

"""
    sf_print_note(text::AbstractString)

Print the note `text`, which begins with "Note", on a line of its own, whatever `show_table` and `verbose` are.
"""
sf_print_note(text::AbstractString) = printstyled(text, "\n"; color = :normal)

# The sentences that end the shape-range and near-degeneracy messages: how to turn them off ("This note" in the note form,
# sf_accuracy_messages).
const _SF_SHAPE_OFF = "This warning may be turned off with sfmodel_fit(..., shape_warning = false); the " *
    "result still records the shape check in result.shape_check."
const _SF_CORNER_OFF = "This warning may be turned off with sfmodel_fit(..., shape_warning = false); the " *
    "result still records the near-degeneracy check in result.accuracy."

# How a message names the transformation rule `rule` of an MCI fit whose family has the default rule `default_rule`.
_sf_rule_text(rule, default_rule) =
    rule === default_rule ? "the default transformation rule (:$rule)" : "the transformation rule :$rule"

# The parts of the message of a row of sf_shape_entry: the subject before the value clause, the mechanism, which
# names the rule of the fit (`default_rule`: the default rule of the family), and what the user can try, which never
# names the rule that the fit already uses.
function _sf_shape_parts(entry, default_rule)
    m, f = entry.method, entry.family
    subject = "The estimated $f shape parameter $(f === :Lomax ? "α" : "k")"
    m === :MSLE && f in (:Weibull, :Lomax) && return (subject = subject,
        mechanism = "With a tail this heavy, MSLE may need substantially more draws than the default to " *
            "approximate the exact log-likelihood accurately, even when the fit reports convergence.",
        remedy = "refit with method = :MCI and transformation = :logistic_2_rule, which is generally more " *
            "accurate for this model, or with substantially more draws")
    (m === :MCI && f in (:Gamma, :Weibull, :Lomax)) ||
        throw(ArgumentError("SF_SHAPE_RANGES has no message for $m $f"))
    density = f === :Gamma   ? "the Gamma density spikes near zero" :
              f === :Weibull ? "the Weibull density spikes near zero and has a heavy tail" :
                               "the Lomax density has a heavy tail"
    remedy = entry.rule === :logistic_2_rule ? "refit with more draws (n_draws)" :
             "refit with transformation = :logistic_2_rule or with more draws (n_draws)"
    return (subject = subject,
            mechanism = "In this range $density, and $(_sf_rule_text(entry.rule, default_rule)) may place too few " *
                "draws there, so the simulated log-likelihood, jlms and bc may not be accurate even when the fit " *
                "reports convergence.",
            remedy = remedy)
end

"""
    sf_shape_check(entry, values) -> NamedTuple

The shape-range verdict for the row `entry` (`sf_shape_entry`) and the estimated shape `values` (a number, or
one value per observation): `(method, family, parameter, rule, threshold, in_range, n_below, n, share,
min_value)`, with `rule` the transformation rule of the fit (`nothing` for MSLE) and `in_range` true when any
value lies below `entry.threshold`. Nothing is printed: a fit prints the message after its integration check
(`sf_shape_detector`, `sf_print_accuracy`).
"""
function sf_shape_check(entry, values)
    vb = sf_values_below(values, entry.threshold)
    return (method = entry.method, family = entry.family, parameter = entry.parameter, rule = entry.rule,
            threshold = entry.threshold, in_range = vb.n_below > 0, n_below = vb.n_below, n = vb.n,
            share = vb.share, min_value = vb.min_value)
end

# The near-degeneracy check (the functions sf_corner_*; `degenerate` in the result field `accuracy`): the range of
# MCI where the truncated normal or the lognormal is nearly a constant. The threshold was found
# under :logistic_1_rule, the default rule of both families. That rule maps a draw t to u = s·t/(1 − t), with the
# scale s = σᵤ for the truncated normal and s = σ (the standard deviation of ln u) for the lognormal; neither
# follows μ. When μ/σᵤ is large, u lies within about σᵤ of μ, an interval that receives about S·(σᵤ/μ)² of the S
# draws; for the lognormal, exp(μ/2)/σ plays the role of μ/σᵤ. MCI therefore loses accuracy once the ratio exceeds
# about √S: in simulated samples of 500 observations the simulated log-likelihood was accurate in every sample up
# to 0.8·√S and inaccurate in every sample from 1.5·√S. The other rules have the same scales, so a nearly
# degenerate distribution is hard to simulate under every rule, and a row applies under every rule with the same
# threshold: :logistic_2_rule stays accurate up to larger ratios, and :expo_rule may be less accurate already at
# much smaller ones. The detector fires when the largest ratio at the estimate, for the variable that the
# transformation is applied to (u* in a scaling-property model and in panel_TFE), exceeds c·√S.
# MSLE has no row, because it draws through the inverse distribution function of the inefficiency term, so its draws
# lie where the term lies.
const SF_CORNER_RANGES = (
    (method = :MCI, family = :TruncatedNormal, ratio = "μ/σᵤ",       c = 0.8),
    (method = :MCI, family = :Lognormal,       ratio = "exp(μ/2)/σ", c = 0.8),
)

"""
    sf_corner_entry(method::Symbol, family::Symbol, rule) -> Union{Nothing, NamedTuple}

The row of `SF_CORNER_RANGES` for `method` and `family` with the transformation rule `rule` of the fit in the
field `rule`: `(method, family, ratio, rule, c)`, or `nothing` when the table has no such row (every MSLE fit, and
every other family). A row applies under every rule, with the same threshold.
"""
function sf_corner_entry(method::Symbol, family::Symbol, rule)
    for row in SF_CORNER_RANGES
        row.method === method && row.family === family &&
            return (method = method, family = family, ratio = row.ratio, rule = rule, c = row.c)
    end
    return nothing
end

"""
    sf_corner_check(entry, ratios, S::Integer) -> NamedTuple

The corner verdict for the row `entry` (`sf_corner_entry`), the ratios at the estimate (a number, or one value
per observation) and the fit's `S` draws per observation:
`(method, family, ratio, rule, c, n_draws, threshold, in_range, n_above, n, share, max_value)`. `threshold` is
c·√S and `rule` the transformation rule of the fit; `in_range` is true when a ratio exceeds the threshold (a
ratio that is NaN counts), `n_above` of the `n` observations (the share `share`) do, and `max_value` is the
largest ratio.
"""
function sf_corner_check(entry, ratios, S::Integer)
    t = entry.c * sqrt(S)
    v = ratios isa Real ? [Float64(ratios)] : Float64[Float64(r) for r in ratios]
    n_above = count(r -> !(r <= t), v)
    return (method = entry.method, family = entry.family, ratio = entry.ratio, rule = entry.rule, c = entry.c,
            n_draws = Int(S), threshold = t, in_range = n_above > 0, n_above = n_above, n = length(v),
            share = n_above / length(v), max_value = maximum(v))
end

# The value clause of a corner message, after the ratio's name: "= 1.06e6 exceeds 51.2, which is 0.8·√S at 4096
# draws" when there is one ratio (or all are equal), otherwise the count beyond the threshold, its share and the
# largest ratio. The ratio has three significant digits and the threshold four, or both as many more as it takes
# to print the ratio above the threshold.
function _sf_corner_clause(cv, all_equal::Bool)
    d = 3
    while d < 17 && !(round(cv.max_value; sigdigits = d) > round(cv.threshold; sigdigits = max(d, 4)))
        d += 1
    end
    r = string(round(cv.max_value; sigdigits = d))
    t = string(round(cv.threshold; sigdigits = max(d, 4)))
    at = "which is $(cv.c)·√S at $(cv.n_draws) draws"
    (cv.n == 1 || all_equal) && return "= $r exceeds $t, $at"
    return "exceeds $t, $at, for $(cv.n_above) of $(cv.n) observations " *
           "($(_sf_share_text((n_below = cv.n_above, n = cv.n, share = cv.share))); largest $r)"
end

# The parts of a corner message: the subject before the value clause, the mechanism, which names the rule of the fit
# (`default_rule`: the default rule of the family), and what the user can try.
function _sf_corner_parts(cv, default_rule)
    tn = cv.family === :TruncatedNormal
    return (subject = "The $(tn ? "truncated-normal" : "lognormal") ratio $(cv.ratio)",
            mechanism = "In this range the inefficiency term is nearly a constant, and " *
                "$(_sf_rule_text(cv.rule, default_rule)) may place too few draws where it lies, so the simulated " *
                "log-likelihood, jlms and bc may not be accurate even when the fit reports convergence. Raising " *
                "n_draws helps less here than changing the method.",
            remedy = tn ? "refit with method = :MSLE, or with method = :MLE where the model has a closed-form " *
                          "likelihood" : "refit with method = :MSLE")
end

"""
The effective sample size below which the JLMS/BC weights of an observation are flagged. For observation i,
ESS_i = (Σ_d w_id)² / Σ_d w_id² over its draws d, from 1 (one draw carries all the weight) to the number of
draws. A value below 10, or one that is not finite, counts (`sf_ess_low`).
"""
const SF_ESS_MIN = 10.0

"""
Whether the effective sample size of MSLE fits counts as a detector: `true`, so an MSLE fit treats it as an MCI
fit does. An observation that is low (`sf_ess_low`) flags the fit, which runs the check under
`integration_check = :when_flagged`, and the fit prints the message that `sf_accuracy_messages` gives.
"""
const SF_MSLE_ESS_DETECTOR = true

"""
    sf_ess_low(e::Real) -> Bool

Whether the effective sample size `e` of an observation is low: below `SF_ESS_MIN`, or not finite.
"""
sf_ess_low(e::Real) = !(isfinite(e) && e >= SF_ESS_MIN)

"""
    sf_ess_check(method::Symbol, ess::AbstractVector, D::Integer; detector::Bool) -> NamedTuple

The effective-sample-size verdict of a fit with `D` draws per observation, from the per-observation values
`ess`: `(method, threshold, in_range, n_below, n, share, min_value, n_draws, detector)`. `in_range` is true when
an observation is low (`sf_ess_low`), `n_below` of the `n` observations (the share `share`) are, `min_value` is
the smallest value, and `detector` tells whether the verdict counts as a detector (`true` for MCI and, with
`SF_MSLE_ESS_DETECTOR`, for MSLE).
"""
function sf_ess_check(method::Symbol, ess::AbstractVector, D::Integer; detector::Bool)
    v = Float64[Float64(e) for e in ess]
    n_below = count(sf_ess_low, v)
    return (method = method, threshold = SF_ESS_MIN, in_range = n_below > 0, n_below = n_below, n = length(v),
            share = n_below / length(v), min_value = minimum(v), n_draws = Int(D), detector = detector)
end

"""
    sf_ess_remedy(method::Symbol, rule = nothing; family = nothing) -> String

What the effective-sample-size warning of a fit by `method` says the user can try. For MCI it depends on the
transformation rule `rule`: a computation under `:logistic_2_rule` is not told to try it, nor is one whose rule
the caller does not know (`nothing`). It also depends on the inefficiency family `family`. The Gamma, the Weibull
and the Lomax have no `method = :MLE`, the Gamma has no `method = :MSLE`, and for small shapes of the Weibull and the
Lomax MSLE is less accurate than MCI under `:logistic_2_rule`. So an MCI fit of these three families is not told to try
another method, and an MSLE fit is told to try MCI under that rule.
"""
function sf_ess_remedy(method::Symbol, rule = nothing; family = nothing)
    if family in (:Gamma, :Weibull, :Lomax)
        method === :MCI || return "increase n_draws, or refit with method = :MCI and transformation = :logistic_2_rule"
        (rule === nothing || rule === :logistic_2_rule) && return "increase n_draws"
        return "increase n_draws or try transformation = :logistic_2_rule"
    end
    method === :MCI || return "increase n_draws, or refit with method = :MCI, or with method = :MLE where the " *
                              "model allows it"
    (rule === nothing || rule === :logistic_2_rule) &&
        return "increase n_draws, or refit with method = :MSLE or :MLE where the model allows it"
    return "increase n_draws, try transformation = :logistic_2_rule, or refit with method = :MSLE or :MLE where " *
           "the model allows it"
end

# The parts of an effective-sample-size message: the value sentence and the remedy (`rule`: the MCI
# transformation rule of the fit; `family`: its inefficiency family; sf_ess_remedy).
function _sf_ess_parts(ev; rule = nothing, family = nothing)
    text = "For $(ev.n_below) of the $(ev.n) observations, the simulated likelihood and the JLMS and BC indices " *
           "are effectively computed from fewer than 10 of the $(ev.n_draws) draws (effective sample size below " *
           "10; smallest $(round(ev.min_value; sigdigits = 3)))."
    return (text = text, remedy = sf_ess_remedy(ev.method, rule; family = family))
end

"""
    sf_shape_detector(entry, values; default_rule = nothing) -> NamedTuple

A detector of a fit, here the shape-range check (`sf_corner_detector` and `sf_ess_detector` give the near-degeneracy check
and the effective sample size): `(verdict, fires, text, remedy, off)`. `verdict` is what the result stores
(`sf_shape_check`, `sf_corner_check`, `sf_ess_check`); `fires` tells whether the detector fired, which runs the
check under `integration_check = :when_flagged` and prints its message (`sf_accuracy_messages`; the effective
sample size prints none when the check reads OK); `text` is the start of the message (the
value clause and the mechanism), `remedy` what the message says the user can try, and `off` the sentence on how to
turn the message off ("" when `shape_warning = false` does not turn it off). `default_rule` is the default
transformation rule of the family of an MCI fit: the message calls the rule of the fit the default rule when the two
are the same.
"""
function sf_shape_detector(entry, values; default_rule = nothing)
    v = sf_shape_check(entry, values)
    v.in_range || return (verdict = v, fires = false, text = "", remedy = "", off = _SF_SHAPE_OFF)
    p = _sf_shape_parts(entry, default_rule)
    clause = _sf_shape_clause(v, values isa Real || allequal(values), entry.threshold)
    return (verdict = v, fires = true, text = p.subject * " " * clause * ". " * p.mechanism, remedy = p.remedy,
            off = _SF_SHAPE_OFF)
end

# The corner detector (see sf_shape_detector) for the row `entry` of sf_corner_entry.
function sf_corner_detector(entry, ratios, S::Integer; default_rule = nothing)
    v = sf_corner_check(entry, ratios, S)
    v.in_range || return (verdict = v, fires = false, text = "", remedy = "", off = _SF_CORNER_OFF)
    p = _sf_corner_parts(v, default_rule)
    clause = _sf_corner_clause(v, ratios isa Real || allequal(ratios))
    return (verdict = v, fires = true, text = p.subject * " " * clause * ". " * p.mechanism, remedy = p.remedy,
            off = _SF_CORNER_OFF)
end

# The effective-sample-size detector (see sf_shape_detector) of a fit by `method` (`:MCI`, or `:MSLE` with
# SF_MSLE_ESS_DETECTOR, which is true) with `D` draws: it fires when an observation is low. It prints no message
# when the check reads OK (sf_accuracy_messages), and `shape_warning = false` does not turn its message off. The
# remedy depends on the inefficiency family `family` and, for an MCI fit, on its transformation rule `rule`
# (sf_ess_remedy).
function sf_ess_detector(method::Symbol, ess::AbstractVector, D::Integer; rule = nothing, family = nothing)
    counts = method === :MCI || SF_MSLE_ESS_DETECTOR
    v = sf_ess_check(method, ess, D; detector = counts)
    (v.in_range && counts) || return (verdict = v, fires = false, text = "", remedy = "", off = "")
    p = _sf_ess_parts(v; rule = rule, family = family)
    return (verdict = v, fires = true, text = p.text, remedy = p.remedy, off = "")
end

"""
    sf_accuracy_verdict(setting, ic, detectors) -> NamedTuple

The result field `accuracy` of an MCI or MSLE fit, `(status, flagged, detectors, reason)`, from the fit's
`integration_check` option `setting`, the result `ic` of the check (`nothing` when it did not run) and the fit's
`detectors`, `(shape, degenerate, ess)`, each a detector or `nothing` where it does not apply. `status` is the
verdict of the check in lower case (`:ok`, `:caution` or `:fail`), or `:unverified` when the check did not run,
is not available or ended in an error; `reason` then says why (otherwise it is ""). `flagged` tells whether a
detector fired, and `detectors` holds their verdicts, `(shape, degenerate, ess)`. A fit without simulation has
`sf_accuracy_exact()`.
"""
function sf_accuracy_verdict(setting, ic, dets)
    shape, degenerate, ess = dets
    _verdict(d) = d === nothing ? nothing : d.verdict
    detectors = (shape = _verdict(shape), degenerate = _verdict(degenerate), ess = _verdict(ess))
    flagged = any(d -> d !== nothing && d.fires, dets)
    status, reason = if ic === nothing
        (:unverified, setting === :when_flagged ? "integration_check = :when_flagged and the fit was not flagged" :
                                                  "integration_check = false")
    elseif ic.status === :not_available
        (:unverified, "not available: " * ic.reason)
    elseif ic.status === :error
        (:unverified, "error: " * ic.reason)
    else
        (Symbol(lowercase(String(ic.status))), "")
    end
    return (status = status, flagged = flagged, detectors = detectors, reason = reason)
end

"""
    sf_accuracy_exact() -> NamedTuple

The field `accuracy` of a fit without simulation (`method = :MLE`): `status = :exact`, no detector.
"""
sf_accuracy_exact() = (status = :exact, flagged = false, detectors = (shape = nothing, degenerate = nothing, ess = nothing),
                       reason = "")

# The sentences on the integration check in the message of a detector that fired, with what the user can try
# (`remedy`): the check reads OK (the note form), or CAUTION or FAIL; it did not run (`integration_check = false`); or
# it is not available or ended in an error.
function _sf_verdict_sentence(acc, ic, remedy)
    acc.status === :ok &&
        return "The integration check of this fit reads OK: the log-likelihood barely changes with four times as " *
               "many draws. If you want to check further, $(remedy), and compare the results."
    (acc.status === :caution || acc.status === :fail) &&
        return "The integration check of this fit reads $(ic.status), so the estimates, standard errors and " *
               "efficiency indices may not be accurate. To address this, $(remedy)."
    notrun = "The integration check was not run for this fit ($(acc.reason)), so its accuracy has not been checked. "
    ic === nothing && return notrun * "To check it, refit with integration_check = true; to compare, $(remedy)."
    return notrun * "To compare, $(remedy)."
end

# The warning when the check reads CAUTION or FAIL and no detector fired; without the shift, the change in the
# log-likelihood only.
function _sf_check_alone_message(m::AbstractString, ic)
    S, S4 = ic.n_draws, ic.n_draws_check
    change = "from $S to $S4 draws the simulated log-likelihood changes by $(sf_loglik_change_text(ic.delta_loglik))"
    shift = ic.shift_available ?
        " and the largest implied parameter shift is $(round(ic.max_shift_se; digits = 2)) standard errors " *
        "($(ic.max_shift_param))" : ""
    head = "Warning ($m): The integration check reads $(ic.status): " * change * shift * "."
    ic.status === :FAIL && return head * " The estimates, standard errors and efficiency indices of this fit may " *
        "therefore not be accurate at $S draws. To address this, refit with more draws; where the model has a " *
        "closed-form likelihood, compare with method = :MLE."
    return head * " The estimates may be sensitive to the number of draws; refit with more draws and compare."
end

"""
    sf_accuracy_messages(method, acc, ic, detectors) -> Vector

The messages that a fit by `method` (`:MCI` or `:MSLE`) prints after its integration check, in order: one for
each detector that fired (shape range, near-degeneracy, effective sample size), which states the verdict of the check and
says what the user can try, or, when none fired and the check reads CAUTION or FAIL, a warning on the check alone.
A detector's message is a warning; when the check reads OK it is a note that begins "Note (MCI):" (or MSLE),
except that the effective sample size then has no message. `detectors` is `(shape, degenerate, ess)`. Each
entry is `(text, note, silenceable)`: `note` for the note form, `silenceable` when `shape_warning = false` turns
it off (every message but the effective-sample-size one).
"""
function sf_accuracy_messages(method, acc, ic, dets)
    m = String(method)
    out = NamedTuple{(:text, :note, :silenceable), Tuple{String, Bool, Bool}}[]
    for (k, d) in enumerate(dets)
        (d === nothing || !d.fires) && continue
        note = acc.status === :ok
        (note && k == 3) && continue      # the effective sample size (dets[3]): no message when the check reads OK
        off = isempty(d.off) ? "" : " " * (note ? replace(d.off, "This warning" => "This note") : d.off)
        push!(out, (text = (note ? "Note ($m): " : "Warning ($m): ") * d.text * " " *
                           _sf_verdict_sentence(acc, ic, d.remedy) * off,
                    note = note, silenceable = !isempty(d.off)))
    end
    if isempty(out) && ic !== nothing && (ic.status === :CAUTION || ic.status === :FAIL)
        push!(out, (text = _sf_check_alone_message(m, ic), note = false, silenceable = true))
    end
    return out
end

"""
    sf_print_accuracy(method, acc, ic, detectors; shape_warning::Bool)

Print the messages of `sf_accuracy_messages`, warnings in yellow (`sf_print_warning`) and notes as plain text
(`sf_print_note`), whatever `show_table` and `verbose` are; with `shape_warning = false` only the
effective-sample-size message.
"""
function sf_print_accuracy(method, acc, ic, dets; shape_warning::Bool)
    for msg in sf_accuracy_messages(method, acc, ic, dets)
        (msg.silenceable && !shape_warning) && continue
        msg.note ? sf_print_note(msg.text) : sf_print_warning(msg.text)
    end
    return nothing
end

"""
    sf_accuracy_after_fit(setting, method, detectors; run_check, shape_warning::Bool) -> (ic, accuracy)

The accuracy step of an MCI or MSLE fit by `method`, after its variance step and its detectors: the integration
check runs when `sf_integration_runs(setting, flagged)` holds, `flagged` telling whether a detector fired
(`run_check()` runs it and returns its result); then the verdict `sf_accuracy_verdict` is formed and the messages
are printed (`sf_print_accuracy`). `setting` is the fit's `integration_check` option and `detectors` is
`(shape, degenerate, ess)`, each a detector or `nothing`. Returns the result of the check (`nothing` when it did not
run) and the verdict.
"""
function sf_accuracy_after_fit(setting, method::Symbol, dets; run_check, shape_warning::Bool)
    flagged = any(d -> d !== nothing && d.fires, dets)
    ic = sf_integration_runs(setting, flagged) ? run_check() : nothing
    acc = sf_accuracy_verdict(setting, ic, dets)
    sf_print_accuracy(method, acc, ic, dets; shape_warning = shape_warning)
    return ic, acc
end

"""
    sf_warn_lomax_mean(n_undefined::Int, n::Int; shape_warning::Bool = true, after_fit::Bool = false)

Print one warning through `sf_print_warning` when `n_undefined`, the number of the `n` observations whose
marginal effects on E(u) in a Lomax fit are NaN, is positive: the Lomax mean E(u) = λ/(α − 1) exists only
for α > 1, so the marginal effects are undefined where α ≤ 1 and are reported as NaN. The counts appear as
"(37 of 500 observations)", as "(all 500 observations)" when `n_undefined == n`, and as "(1 observation)"
when `n` is 1. The warning prints whatever `show_table` and `verbose` are and says nothing about the
estimates; nothing prints when `n_undefined` is 0 or `shape_warning` (the fit's option) is `false`. After a
fit (`after_fit = true`) the warning adds how to turn it off; `predict` calls it with the defaults.
"""
function sf_warn_lomax_mean(n_undefined::Int, n::Int; shape_warning::Bool = true, after_fit::Bool = false)
    (n_undefined > 0 && shape_warning) || return nothing
    obs = n == 1 ? "1 observation" :
          n_undefined == n ? "all $n observations" : "$n_undefined of $n observations"
    off = after_fit ? " This warning may be turned off with sfmodel_fit(..., shape_warning = false); the " *
                      "marginal effects are NaN there either way." : ""
    sf_print_warning("Warning: The Lomax mean E(u) = λ/(α − 1) exists only for α > 1, so the marginal " *
                     "effects on E(u) are undefined where α ≤ 1 and are reported as NaN ($obs)." * off)
    return nothing
end

"""
    sf_copula_boundary(family::Symbol) -> Union{Nothing, NamedTuple}

For a copula whose independence lies on the boundary of its parameter space, `(name, boundary)`: the Clayton
(`:Clayton`, independence as ρ → 0), the Clayton 90° (`:Clayton90`, ρ → 0) and the Gumbel (`:Gumbel`, ρ = 1).
`nothing` for any other family, among them the Gaussian, whose independence (ρ = 0) is an interior point.
"""
sf_copula_boundary(family::Symbol) =
    family === :Clayton   ? (name = "Clayton", boundary = "ρ → 0") :
    family === :Clayton90 ? (name = "Clayton 90°", boundary = "ρ → 0") :
    family === :Gumbel    ? (name = "Gumbel", boundary = "ρ = 1") : nothing

"""
    sf_copula_table_note(family::Symbol) -> String

The note printed under the copula table of a fit whose copula has its independence on the boundary of the
parameter space (`sf_copula_boundary`): the quantities by which the dependence is judged, their values under
independence, and the test of independence. "" for any other family.
"""
function sf_copula_table_note(family::Symbol)
    b = sf_copula_boundary(family)
    b === nothing && return ""
    return "Note: for the $(b.name) copula, the dependence is judged by ρ and Kendall's τ (independence: " *
           "$(b.boundary), τ = 0). To test independence, use lrtest against the model without a copula; see the " *
           "manual, Identification and testing."
end

end # module SFAccuracy
