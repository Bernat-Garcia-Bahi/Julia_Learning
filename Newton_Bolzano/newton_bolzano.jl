try; import KaimonSlate; catch; error("This is a Kaimon Slate notebook — running it as plain Julia needs the KaimonSlate runtime in this environment. Add it with `import Pkg; Pkg.add(\"KaimonSlate\")`, or open it in Kaimon Slate."); end; KaimonSlate.standalone!(@__MODULE__; dir=@__DIR__)

#%% md id=intro
@md raw"""
# One-dimensional optimization: Newton and Bolzano

Minimizing a function \(f(x)\) of one variable is, thanks to the first-order condition, the same as finding a zero of its derivative \(f'(x)\). This notebook studies how to find that zero and connects two classical ideas from numerical analysis:

- **[Bolzano's theorem](#sec-bolzano)** (the special case of the intermediate value theorem) guarantees that a zero exists inside an interval where the function changes sign. It leads to the **[bisection method](#sec-bisection)**, which is slow but safe.
- **[Newton's method](#sec-newton)** approximates the function by a parabola at each step and jumps directly to its minimum. It is much faster, but it can fail if the starting point is not good enough.
- The **[final section](#sec-hybrid)** combines both: it uses Bolzano's guarantee to supervise Newton, obtaining a method that is fast and robust at the same time.

The controls change the calculations, not only the appearance of the plots. The cells with plotting and control code are folded by default, but the algorithm functions are visible.
"""

#%% code id=setup hidecode
using CairoMakie

CairoMakie.activate!(type = "png", px_per_unit = 1)
set_theme!(theme_dark())

"Ready"

#%% md id=problem
@md raw"""
<a id="sec-problem"></a>

## The problem: from minimizing to finding a zero

Consider the function

\[
f(x) = x^4 - 4x^2 + x.
\]

A **local minimum** \(x^\star\) of \(f\) satisfies the **first-order condition** \(f'(x^\star)=0\) (the slope is zero) and the **second-order condition** \(f''(x^\star)>0\) (the curve is concave up). With

\[
f'(x) = 4x^3 - 8x + 1, \qquad f''(x) = 12x^2 - 8, \qquad f'''(x) = 24x,
\]

the function \(g(x) := f'(x)\) has three zeros. Two of them are local minima and one is a local maximum: the second derivative tells them apart. So minimizing \(f\) and finding a zero of \(g\) are the same problem. From here on, everything reduces to finding the root of a one-variable function.
"""

#%% code id=defs hidecode
f(x)   = x^4 - 4x^2 + x
g(x)   = 4x^3 - 8x + 1      # f'
gp(x)  = 12x^2 - 8          # f''
gpp(x) = 24x                # f'''

xdom = range(-2.3, 2.3; length=600)

"Ready"

#%% md id=bolzano
@md raw"""
<a id="sec-bolzano"></a>

## Bolzano's theorem: a guaranteed zero

**Bolzano's theorem.** Let \(g\) be continuous on \([a,b]\). If \(g(a)\) and \(g(b)\) have opposite signs, that is \(g(a)\,g(b)<0\), then there exists at least one \(c\in(a,b)\) such that \(g(c)=0\).

It is an existence result: it says that a zero exists, but not where it is or how to find it. The hypothesis is sufficient but not necessary: a function can have two zeros inside \([a,b]\) and still have endpoint values with the same sign. An interval \([a,b]\) that satisfies the hypothesis is called a **valid bracket** (with a single sign change, if there is only one zero inside).

Move the two sliders and watch how the bracket changes over \(g\). The color shows whether Bolzano's hypothesis holds (green) or not (red).
"""

#%% code id=bolzano_controls hidecode
@bind bz_a Slider(-2.2:0.05:2.2; default=0.5, label="a")
@bind bz_b Slider(-2.2:0.05:2.2; default=2.0, label="b")

#%% code id=bolzano_plot controls=[bz_a,bz_b]
bz_lo, bz_hi = min(bz_a, bz_b), max(bz_a, bz_b)
bz_ok = g(bz_lo) * g(bz_hi) < 0
bz_col = bz_ok ? :lime : :red

fig1 = Figure(size=(720, 400))
ax1 = Axis(fig1[1, 1];
    title = bz_ok ? "Valid bracket: g has a zero inside [a, b]" :
                    "Invalid bracket: Bolzano says nothing",
    xlabel = "x", ylabel = "g(x) = f'(x)")

lines!(ax1, xdom, g.(xdom); color=:cyan, linewidth=2)
hlines!(ax1, [0.0]; color=:gray, linestyle=:dash)
vspan!(ax1, bz_lo, bz_hi; color=(bz_col, 0.15))
scatter!(ax1, [bz_lo, bz_hi], [g(bz_lo), g(bz_hi)];
    color=bz_col, markersize=14)
ylims!(ax1, -30, 30)
fig1

#%% code id=bolzano_value
(; a=bz_lo, b=bz_hi, g_a=g(bz_lo), g_b=g(bz_hi), valid=bz_ok)

#%% md id=bisection
@md raw"""
<a id="sec-bisection"></a>

## Bisection: the method Bolzano gives for free

If \(g(a)\,g(b)<0\), the midpoint \(m=(a+b)/2\) splits the interval into two parts. We only need the sign of \(g(m)\) to know which part keeps the sign change, and we keep that part. The resulting bracket is again valid, and it has half the width.

So at each iteration we have an **invariant**: the root is always inside the bracket. After \(n\) iterations the width is \((b-a)/2^n\), so the error is halved at every step. This is **linear convergence**: we gain roughly one bit of precision per iteration. For any \(g\) with \(g(a)g(b)<0\), the method always converges, without derivatives and without any extra condition.

The following function implements the algorithm. It uses `@assert` because, if Bolzano's hypothesis does not hold, it is better to stop than to return a meaningless result.
"""

#%% code id=bisection_method
"""
    bisection(g, a, b, n) -> path

Bisection of `g` on `[a, b]`. Requires `g(a) * g(b) < 0`.
Returns the list of brackets `(a, b)` after each iteration; the root estimate
is the midpoint of the last one.
"""
function bisection(g, a, b, n)
    @assert g(a) * g(b) < 0 "the interval does not satisfy Bolzano's hypothesis"
    path = [(a, b)]
    for _ in 1:n
        m = (a + b) / 2
        if g(a) * g(m) < 0      # the sign change is in [a, m]
            b = m
        else                    # the sign change is in [m, b]
            a = m
        end
        push!(path, (a, b))
    end
    path
end;

#%% code id=bisection_controls hidecode
@bind bis_n Slider(0:25; default=0, label="bisection iterations")

#%% code id=bisection_plot controls=bis_n hidecode
bis_path = bisection(g, 1.0, 2.0, 25)
bis_a, bis_b = bis_path[bis_n + 1]
bis_m = (bis_a + bis_b) / 2

fig2 = Figure(size=(720, 400))
ax2 = Axis(fig2[1, 1];
    title = "Bisection of g(x) = f'(x) on [1, 2]",
    xlabel = "x", ylabel = "g(x)")

lines!(ax2, xdom, g.(xdom); color=:cyan, linewidth=2)
hlines!(ax2, [0.0]; color=:gray, linestyle=:dash)
vspan!(ax2, bis_a, bis_b; color=(:orange, 0.25))
scatter!(ax2, [bis_a, bis_b], [g(bis_a), g(bis_b)]; color=:orange, markersize=12)
scatter!(ax2, [bis_m], [g(bis_m)]; color=:yellow, marker=:diamond, markersize=14)
xlims!(ax2, 0.8, 2.2); ylims!(ax2, -10, 20)
fig2

#%% code id=bisection_value hidecode
(; iteration=bis_n, bracket=(bis_a, bis_b), width=bis_b - bis_a, midpoint=bis_m)

#%% md id=critical
@md raw"""
<a id="sec-critical"></a>

## The three critical points

We apply bisection to the three valid brackets shown in the previous figure (one for each zero of \(g\)). After 60 iterations the width is of order \(10^{-18}\), below the precision of `Float64`, so the midpoint is the zero to machine precision.
"""

#%% code id=critical_points
_br1 = last(bisection(g, -2.0, -1.0, 60))
_br2 = last(bisection(g,  0.0,  0.5, 60))
_br3 = last(bisection(g,  1.0,  2.0, 60))

crit_points = (sum(_br1) / 2, sum(_br2) / 2, sum(_br3) / 2)   # (minimum, maximum, minimum)

#%% code id=critical_plot hidecode
fig3 = Figure(size=(720, 400))
ax3 = Axis(fig3[1, 1];
    title = "f(x) = x⁴ − 4x² + x and its critical points",
    xlabel = "x", ylabel = "f(x)")

lines!(ax3, xdom, f.(xdom); color=:cyan, linewidth=2)
scatter!(ax3, [crit_points[1], crit_points[3]], f.([crit_points[1], crit_points[3]]);
    color=:lime, markersize=14, label="local minima")
scatter!(ax3, [crit_points[2]], [f(crit_points[2])];
    color=:orange, marker=:utriangle, markersize=14, label="local maximum")
axislegend(ax3; position=:rt)
fig3

#%% md id=newton
@md raw"""
<a id="sec-newton"></a>

## Newton's method: jumping to the vertex of a parabola

Bisection only uses the signs of \(g\). Newton also uses its slope. The idea is to approximate \(f\) near \(x_k\) by its **osculating parabola** (the second-order Taylor polynomial):

\[
f(x)\approx f(x_k) + f'(x_k)(x-x_k) + \tfrac12 f''(x_k)(x-x_k)^2.
\]

This parabola has the same value, slope and curvature as \(f\) at \(x_k\). Its vertex is the point where its derivative vanishes:

\[
f'(x_k) + f''(x_k)(x-x_k)=0 \quad\Longrightarrow\quad
\boxed{\,x_{k+1} = x_k - \frac{f'(x_k)}{f''(x_k)}\,}.
\]

This is exactly one step of Newton's method for the root of \(g=f'\): we linearize \(g\) at \(x_k\) and look for where it vanishes. That is why Newton can be seen both as a *minimization* method and as a *root-finding* method.

The step is only defined if \(f''(x_k)\neq 0\), that is, if the parabola is not flat. The function below stores the trajectory and stops if the step is not meaningful or if the iteration diverges.
"""

#%% code id=newton_method
"""
    newton(x0, n) -> path

Newton's method for the root of `g` (equivalently, for the minimum of `f`).
Returns the list of points `x₀, x₁, …` produced, up to `n` steps.
"""
function newton(x0, n; gfun=g, gpfun=gp)
    path = [x0]
    x = x0
    for _ in 1:n
        d = gpfun(x)
        abs(d) < 1e-14 && break          # f''(x) ≈ 0: the step is not defined
        x = x - gfun(x) / d
        push!(path, x)
        abs(x) > 1e4 && break            # it has diverged
    end
    path
end;

#%% code id=newton_controls hidecode
@bind nt_x0 Slider(-2.2:0.02:2.2; default=1.8, label="x₀ (starting point)")
@bind nt_iter Slider(0:8; default=0, label="iteration shown")

#%% code id=newton_plot controls=[nt_x0,nt_iter] hidecode
nt_path = newton(nt_x0, 8)
nt_k = clamp(nt_iter, 0, length(nt_path) - 1)
nt_xk = nt_path[nt_k + 1]
nt_xnext = nt_k < length(nt_path) - 1 ? nt_path[nt_k + 2] : nt_xk

# Osculating parabola of f at the current point
nt_P(x) = f(nt_xk) + g(nt_xk) * (x - nt_xk) + 0.5 * gp(nt_xk) * (x - nt_xk)^2

fig4 = Figure(size=(720, 420))
ax4 = Axis(fig4[1, 1];
    title = "Osculating parabola at iteration $nt_k",
    xlabel = "x", ylabel = "f(x)")

lines!(ax4, xdom, f.(xdom); color=:cyan, linewidth=2, label="f")
lines!(ax4, xdom, nt_P.(xdom); color=:orange, linewidth=1.5, linestyle=:dash, label="parabola at xₖ")
scatter!(ax4, [nt_xk], [f(nt_xk)]; color=:orange, markersize=14, label="xₖ")
scatter!(ax4, [nt_xnext], [f(nt_xnext)]; color=:yellow, marker=:diamond, markersize=14, label="xₖ₊₁")
ylims!(ax4, -7, 8)
axislegend(ax4; position=:rt)
fig4

#%% code id=newton_value hidecode
(; iteration=nt_k, xk=nt_xk, xk1=nt_xnext, trajectory=nt_path[1:nt_k + 1])

#%% md id=convergence
@md raw"""
<a id="sec-convergence"></a>

## Quadratic convergence

Let \(x^\star\) be a simple zero of \(g\) (where \(f''(x^\star)\neq 0\)) and \(e_k = x_k - x^\star\) the error. A Taylor expansion of \(g\) around \(x^\star\) gives

\[
e_{k+1} \approx \frac{f'''(x^\star)}{2\,f''(x^\star)}\; e_k^{\,2}.
\]

The error is squared at every step: if we have \(d\) correct digits, the next iterate has roughly \(2d\). This is **quadratic convergence**. Compare it with bisection, which gains only one bit per step. On a logarithmic scale, Newton appears as a curve that drops faster and faster, while bisection is a straight line.

For our \(f\), at the root \(x^\star\approx1.347\) the constant is \(f'''(x^\star)/(2f''(x^\star))\approx 1.17\). The plot below confirms it.

Move Newton's starting point. It must be in the basin of the right-hand minimum (roughly between 1 and 2). We will see what happens outside it later.
"""

#%% code id=convergence_controls hidecode
@bind cv_x0 Slider(1.0:0.01:2.0; default=1.6, label="Newton's x₀")

#%% code id=convergence_plot controls=cv_x0 hidecode
cv_root = crit_points[3]
cv_nerr = abs.(newton(cv_x0, 8) .- cv_root)
cv_berr = [(b - a) / 2 for (a, b) in bisection(g, 1.0, 2.0, 25)]

cv_nerr_plot = max.(cv_nerr, 1e-18)
cv_berr_plot = max.(cv_berr, 1e-18)

fig5 = Figure(size=(720, 420))
ax5 = Axis(fig5[1, 1];
    title = "Error on a logarithmic scale",
    xlabel = "iteration k", ylabel = "|xₖ − x*|", yscale = log10)

lines!(ax5, 0:length(cv_nerr_plot)-1, cv_nerr_plot; color=:orange, linewidth=2, label="Newton (quadratic)")
scatter!(ax5, 0:length(cv_nerr_plot)-1, cv_nerr_plot; color=:orange, markersize=7)
lines!(ax5, 0:length(cv_berr_plot)-1, cv_berr_plot; color=:cyan, linewidth=2, label="Bisection (linear)")
scatter!(ax5, 0:length(cv_berr_plot)-1, cv_berr_plot; color=:cyan, markersize=5)
ylims!(ax5, 1e-17, 1.0)
axislegend(ax5; position=:lb)
fig5

#%% code id=convergence_value hidecode
(; x0=cv_x0, newton_errors=round.(cv_nerr[1:min(6, end)]; sigdigits=3))

#%% md id=failure
@md raw"""
<a id="sec-failure"></a>

## When Newton fails

Newton is local: it only sees the parabola near the current point. This has two consequences that bisection does not have.

1. **If \(f''(x_k)\approx 0\)**, the ratio \(f'/f''\) blows up. This happens at the **inflection points** of \(f\), where \(f''\) changes sign. For this \(f\), \(f''(x)=12x^2-8\) vanishes at \(x=\pm\sqrt{2/3}\approx\pm0.8165\). You can check it with the Newton plot above: if you set \(x_0\) just above \(0.8165\), the first jump is enormous.

2. **Which zero we find depends on the starting point.** Bolzano guarantees that a zero exists inside a bracket, but it does not say which zero a local method will find, nor that it will find one at all. Here each of the three critical points has its own basin of attraction, and the boundary between basins is very sensitive.

The grid below applies Newton to many starting points around the inflection point. Each point is colored by the critical point it converges to (blue and green: the two minima; orange: the maximum; red: no convergence). Use the slider to zoom in: the color change happens exactly at the inflection point.
"""

#%% code id=newton_target hidecode
"""
    newton_target(x0) -> Int

Index of the critical point (1, 2 or 3) to which Newton converges from `x0`, or `0` if it does not converge.
"""
function newton_target(x0; n=60, tol=1e-6)
    path = newton(x0, n)
    xf = last(path)
    (isfinite(xf) && abs(xf) <= 1e4) || return 0
    _, idx = findmin(abs.(xf .- crit_points))
    abs(xf - crit_points[idx]) < tol ? idx : 0
end;

#%% code id=failure_controls hidecode
@bind fz_half Slider(0.005:0.005:1.0; default=0.6, label="half-width of the window")

#%% code id=failure_plot controls=fz_half hidecode
fz_infl = sqrt(2 / 3)
fz_xs = range(fz_infl - fz_half, fz_infl + fz_half; length=400)
fz_targets = newton_target.(fz_xs)

fz_colors = [t == 1 ? :deepskyblue : t == 2 ? :orange : t == 3 ? :lime : :red for t in fz_targets]

fig6 = Figure(size=(720, 240))
ax6 = Axis(fig6[1, 1];
    title = "Critical point reached by Newton, as a function of x₀",
    xlabel = "x₀", yticksvisible=false, yticklabelsvisible=false)
scatter!(ax6, fz_xs, zeros(length(fz_xs)); color=fz_colors, markersize=8)
vlines!(ax6, [fz_infl]; color=:white, linestyle=:dash, linewidth=1)
ylims!(ax6, -0.5, 0.5)
fig6

#%% md id=hybrid
@md raw"""
<a id="sec-hybrid"></a>

## Newton safeguarded by Bolzano

We can combine both methods. The idea is to always keep a valid bracket \([a,b]\) with \(g(a)\,g(b)<0\), that is, to preserve Bolzano's hypothesis at every iteration. At each step:

1. We compute the Newton step \(x_{\text{N}} = x_k - g(x_k)/g'(x_k)\).
2. We accept it only if it falls **strictly inside** \([a,b]\). Otherwise we have no guarantee that it helps, so we take a bisection step \((a+b)/2\) instead.
3. We update the bracket exactly as in bisection, so the sign change is preserved.

This way the root never escapes the bracket. When the iteration reaches the region where Newton works well, its steps fall inside the bracket and the convergence is quadratic. This idea is the basis of real methods such as **Brent's method**, which alternates interpolation and bisection.

In the comparison below, the bracket is \([0.5,\,2.0]\) (where \(g(0.5)<0<g(2)\), and it contains only the right-hand root). The starting point \(x_0\) lies inside the bracket. If you move it to a place where the Newton step is poor, the safeguarded method rescues it.
"""

#%% code id=hybrid_method
"""
    safeguarded_newton(g, gp, a, b, x0, n) -> path

Newton safeguarded by Bolzano: it always keeps a bracket `[a, b]` with `g(a) * g(b) < 0`.
It accepts the Newton step only if it falls strictly inside the bracket. When `xn` is `NaN`
(for example if `gp(x) ≈ 0`) the comparison is false and the step is rejected automatically.
Returns a list of tuples `(x, a, b, step)` where `step` is `:newton`, `:bisection` or `:start`.
"""
function safeguarded_newton(g, gp, a, b, x0, n)
    @assert g(a) * g(b) < 0 "the interval does not satisfy Bolzano's hypothesis"
    x = x0
    path = [(x=x, a=a, b=b, step=:start)]
    for _ in 1:n
        gx, gpx = g(x), gp(x)
        xn = abs(gpx) > 1e-14 ? x - gx / gpx : NaN
        step, x_new = (a < xn < b) ? (:newton, xn) : (:bisection, (a + b) / 2)
        if g(a) * g(x_new) < 0     # keeps the sign change inside the bracket
            b = x_new
        else
            a = x_new
        end
        x = x_new
        push!(path, (x=x, a=a, b=b, step=step))
    end
    path
end;

#%% code id=hybrid_controls hidecode
@bind hy_x0 Slider(0.52:0.01:1.98; default=0.7, label="x₀ inside the bracket [0.5, 2.0]")

#%% code id=hybrid_plot controls=hy_x0 hidecode
hy_root = crit_points[3]
hy_path = safeguarded_newton(g, gp, 0.5, 2.0, hy_x0, 12)
hy_err = [abs(p.x - hy_root) for p in hy_path]
hy_nt_err = [abs(x - hy_root) for x in newton(hy_x0, 12)]

hy_plot_err = max.(min.(hy_err, 1e6), 1e-18)
hy_plot_nt = max.(min.(hy_nt_err, 1e6), 1e-18)

fig7 = Figure(size=(720, 420))
ax7 = Axis(fig7[1, 1];
    title = "Plain Newton vs. safeguarded Newton (x₀ = $(round(hy_x0; digits=2)))",
    xlabel = "iteration k", ylabel = "|xₖ − x*|", yscale = log10)

lines!(ax7, 0:length(hy_plot_nt)-1, hy_plot_nt; color=:red, linewidth=2, label="Plain Newton")
scatter!(ax7, 0:length(hy_plot_nt)-1, hy_plot_nt; color=:red, markersize=6)
lines!(ax7, 0:length(hy_plot_err)-1, hy_plot_err; color=:lime, linewidth=2, label="Safeguarded Newton")
scatter!(ax7, 0:length(hy_plot_err)-1, hy_plot_err; color=:lime, markersize=6)
ylims!(ax7, 1e-17, 1e6)
axislegend(ax7; position=:lb)
fig7

#%% code id=hybrid_steps hidecode
(; x0=hy_x0, steps=[p.step for p in hy_path][1:min(8, end)])

#%% md id=closing
@md raw"""
<a id="sec-closing"></a>

## To explore

Some questions to try with the controls, without checked answers:

- With \(x_0 = 0.7\) (inside the bracket \([0.5,2]\)), what is the first decision of the safeguarded method? Why is the Newton step rejected?
- Once the safeguarded method is close to the root, are all its steps Newton steps? What happens when machine precision is reached?
- If you change the bracket to \([0.5, 1.0]\), what happens? Which zero is found, and why?
- For which \(x_0\) does plain Newton converge to the left-hand minimum? Relate the answer to the sign of \(f''\).
"""

# ╔═╡ Slate.env · notebook packages (auto-maintained — manage via the package panel)
#   CairoMakie  13f3f980-e62b-5c42-98c6-ff1f3baf88f0
# ╚═╡
# ╔═╡ Slate.config · per-notebook settings (Settings panel)
#   docid = 7c1e4a92-3f5d-4b8e-9a61-2d0c8e5f1b37
#   format = 2
# ╚═╡
