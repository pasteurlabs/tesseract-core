# Example gallery: Building blocks

```{toctree}
:name: example-gallery
:caption: Example gallery
:maxdepth: 2
:hidden:
:glob:
building-blocks/helloworld.md
building-blocks/vectoradd.md
building-blocks/univariate.md
building-blocks/fortran.md
building-blocks/enzyme.md
building-blocks/matlab.md
building-blocks/packagedata.md
building-blocks/arm64.md
building-blocks/localpackage.md
building-blocks/lockfile.md
building-blocks/dataloader.md
building-blocks/file_io.md
building-blocks/binref_passthrough.md
building-blocks/finitediff.md
building-blocks/gradient-fallbacks.md
building-blocks/python_function.md
```

This is a gallery of small Tesseract examples, each showing one feature, that can act as starting points to define your own Tesseracts.

You can also find these Tesseracts in the `examples` directory of the [code repository](https://github.com/pasteurlabs/tesseract-core).

```{important}
**Beyond the examples**: For applications that *use* Tesseracts in workflows, check out the [Demos & tutorials](../demo/demo.md) and the [showcase on the User Forum](https://si-tesseract.discourse.group/c/showcase/11).
```

::::{grid} 2
:gutter: 2

:::{grid-item-card} HelloWorld
:link: building-blocks/helloworld
:link-type: doc

A simple "hello world" Tesseract.
:::
:::{grid-item-card} VectorAdd
:link: building-blocks/vectoradd
:link-type: doc

Tesseract performing vector addition. Highlighting simple array operations and how to use the Tesseract Python SDK.
:::
:::{grid-item-card} Univariate
:link: building-blocks/univariate
:link-type: doc

A Tesseract that wraps the univariate Rosenbrock function, which is a common test problem for optimization algorithms.
:::
:::{grid-item-card} Fortran integration
:link: building-blocks/fortran
:link-type: doc

Wrapping a Fortran heat equation solver. Demonstrates subprocess-based integration for legacy compiled code.
:::
:::{grid-item-card} Differentiating compiled code
:link: building-blocks/enzyme
:link-type: doc

Differentiating a Fortran solver with Enzyme. Demonstrates exact, machine-precision JVP and VJP for compiled code with no hand-written adjoints.
:::
:::{grid-item-card} MATLAB integration
:link: building-blocks/matlab
:link-type: doc

Wrapping a MATLAB spring-mass-damper ODE solver. Demonstrates using the official MathWorks Docker image to run MATLAB code via `matlab -batch`.
:::
:::{grid-item-card} Package data
:link: building-blocks/packagedata
:link-type: doc

A guide on including local files into a built Tesseract.
:::
:::{grid-item-card} PyVista on ARM64
:link: building-blocks/arm64
:link-type: doc

A guide showcasing how to use custom build steps to install pyvista within an ARM64 Tesseract.
:::
:::{grid-item-card} Local dependencies
:link: building-blocks/localpackage
:link-type: doc

A guide on installing local Python packages into a Tesseract.
:::

:::{grid-item-card} Lockfile
:link: building-blocks/lockfile
:link-type: doc

Install a Tesseract's dependencies from a PEP 751 lockfile (`pylock.toml`) for a
fully pinned, resolution-free build.
:::
:::{grid-item-card} Data loader
:link: building-blocks/dataloader
:link-type: doc

Tesseract that loads in data samples from a folder without loading them into memory.
:::

:::{grid-item-card} Input/output path references
:link: building-blocks/file_io
:link-type: doc

Tesseract that passes files and directories through the input/output mounts
instead of serializing their contents into the request payload.
Useful when inputs or outputs are large on disk, or consist of
many (or a variable number of) files.
:::

:::{grid-item-card} On-disk arrays with BinrefArray
:link: building-blocks/binref_passthrough
:link-type: doc

Return large arrays that a solver wrote to disk without reading them back into
memory. The runtime forwards the on-disk bytes straight to the client. _(Experimental)_
:::

:::{grid-item-card} Finite difference gradients
:link: building-blocks/finitediff
:link-type: doc

Make any Tesseract differentiable without implementing analytical gradients.
Useful for prototyping and complex nested schemas. _(Experimental)_
:::

:::{grid-item-card} Gradient endpoint derivation fallbacks
:link: building-blocks/gradient-fallbacks
:link-type: doc

Derive missing gradient endpoints (JVP, VJP, Jacobian) from ones you have
already implemented. _(Experimental)_
:::

:::{grid-item-card} Function-valued inputs
:link: building-blocks/python_function
:link-type: doc

Accept a function as an input, given as Python source code and checked against
a declared signature. _(Experimental)_
:::

::::
