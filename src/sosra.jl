# SOSRA coefficients from StochasticDiffEq, specialized to additive noise.
const SOSRA_ALPHA1 = 0.2889875f0
const SOSRA_ALPHA2 = 0.68598807f0
const SOSRA_ALPHA3 = 0.025024459f0
const SOSRA_A21 = 0.6923962f0
const SOSRA_A31 = -3.1609142f0
const SOSRA_A32 = 4.1609144f0
const SOSRA_B21 = 1.3371633f0
const SOSRA_B31_B32 = 1.442371f0 + 1.8632741f0
const SOSRA_INV_SQRT3 = inv(sqrt(3.0f0))

# Number of fixed steps in tspan, which must hold a whole number of them.
function step_count(tspan, dt)
    dt = Float32(dt)
    dt > 0.0f0 || throw(ArgumentError("dt must be positive"))
    duration = Float32(tspan[2] - tspan[1])
    duration >= 0.0f0 || throw(ArgumentError("tspan must run forward"))
    steps = round(Int, duration / dt)
    tolerance = 8.0f0 * eps(Float32) * max(duration, 1.0f0)
    abs(steps * dt - duration) <= tolerance || throw(ArgumentError(
        "tspan must contain an integer number of fixed dt steps",
    ))
    return steps, dt
end

# The steps after which the state is saved, each with its time.
function save_schedule(tspan, dt, saveat, run_steps, total_steps)
    schedule = Pair{Int, Float32}[]
    if saveat isa Number
        interval = Float32(saveat)
        isfinite(interval) && interval > 0.0f0 || throw(ArgumentError(
            "saveat must be positive",
        ))
        interval_steps, _ = step_count(
            (0.0f0, interval), dt,
        )
        interval_steps > 0 || throw(ArgumentError(
            "saveat must be at least one dt",
        ))
        for (index, step) in enumerate(interval_steps:interval_steps:run_steps)
            push!(schedule, step => tspan[1] + index * interval)
        end
    elseif saveat != ()
        t0 = tspan[1]
        for time in saveat
            saved_time = Float32(time)
            relative_time = saved_time - t0
            isfinite(relative_time) && relative_time >= 0.0f0 ||
                throw(ArgumentError("saveat times must lie inside tspan"))
            step, _ = step_count(
                (0.0f0, relative_time), dt,
            )
            step <= total_steps ||
                throw(ArgumentError("saveat times must lie inside tspan"))
            0 < step <= run_steps && push!(schedule, step => saved_time)
        end
        sort!(schedule; by=first)
        unique!(first, schedule)
    end
    final_time = run_steps == total_steps ?
        tspan[2] : tspan[1] + run_steps * dt
    if isempty(schedule) || first(schedule[end]) != run_steps
        push!(schedule, run_steps => final_time)
    else
        schedule[end] = run_steps => final_time
    end
    return schedule
end
