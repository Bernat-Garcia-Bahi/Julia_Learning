# Julia Learning: Newton's method and Bolzano's theorem

An interactive [Kaimon Slate](https://github.com/kahliburke/KaimonSlate.jl) notebook on one-dimensional optimization. It connects minimization with root finding: a minimum of a smooth function is a zero of its derivative, so the problem reduces to finding that zero.

The notebook covers:

- **Bolzano's theorem**: existence of a zero where a function changes sign, with interactive brackets.
- **Bisection**: the method that Bolzano's theorem gives directly. Linear convergence.
- **Newton's method**: derived from the osculating parabola, with an interactive view of each step.
- **Quadratic convergence**: compared with bisection on a logarithmic scale.
- **Failure modes**: inflection points and the dependence of the result on the starting point.
- **Safeguarded Newton**: Newton's method supervised by a bisection bracket, which keeps Bolzano's guarantee at every iteration.

The notebook is in English. The controls change the calculations, not only the plots.

## Files

```
Newton_Bolzano/
└── newton_bolzano.jl    # Kaimon Slate notebook
```

## Running the notebook

1. Install Julia. The recommended way is [juliaup](https://github.com/JuliaLang/juliaup).

2. Install Kaimon Slate as a Julia app (once). In the Julia REPL, press `]` and run:

   ```
   pkg> app add KaimonSlate
   ```

   This installs the `slate` command into `~/.julia/bin`. Make sure that directory is on your `PATH`.

3. Clone the repository and start the notebook from its root:

   ```
   git clone https://github.com/Bernat-Garcia-Bahi/Julia_Learning.git
   cd Julia_Learning
   slate Newton_Bolzano/newton_bolzano.jl
   ```

The notebook manages its own packages. It uses `CairoMakie` for the plots.

## Notes

This is a learning notebook, not part of a published project. Feedback is welcome.
