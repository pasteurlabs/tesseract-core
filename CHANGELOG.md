# Changelog

All notable changes to this project will be documented in this file.

## [1.17.0] - 2026-12-14

### Features

- *(sdk)* Add schema_tree module to parse Tesseract OpenAPI schemas and map over payloads (#949)
- *(runtime)* Support NamedTuples, dataclasses and TypedDicts in schemas (#957)
- *(sdk)* Expose schema_tree's private fold as public schema_tree.fold (#958)
- *(runtime)* Add tesseract-runtime apidoc command (#967)
- *(runtime)* Accept global options after the command (#971)
- *(sdk)* Add tesseract build-venv, and tesseract from-source as a shorthand for the Tesseract's runtime (#968)

### Bug Fixes

- *(runtime)* Divide finite differences by the step the dtype applied (#944)
- *(cli)* Print a Tesseract's command help once (#972)
- *(sdk)* Clean up an interrupted local serve and reach 0.0.0.0 on loopback (#973)
- *(sdk)* Reach a container published on every interface at 127.0.0.1 (#974)
- Require typer>=0.26.8 in the SDK, and print the "Did you mean" suggestion once (#970)
- *(runtime)* Report invalid inputs on the CLI as plain lines, not as a usage error (#975)
- *(runtime)* Give specific, consistent input validation errors across CLI, HTTP and SDK (#977)
- *(runtime)* Divide finite_difference_jvp by the applied step along the tangent (#965)
- *(sdk)* Stop from_source Tesseracts outliving their parent on Windows (#966)
- *(runtime)* Make the nixl transport work between a container and its host on NIXL 1.6 (#992)

### Documentation

- Ignore IOP DOI in linkcheck, since IOP blocks CI runners (#959)
- Remove dead Harmonicut link from hackathon winners post (#964)

## [1.16.1] - 2026-11-21

### Bug Fixes

- *(sdk)* Let custom build steps compile C extensions against the bundled Python (#947)

## [1.16.0] - 2026-11-20

### Features

- *(runtime)* Expose an array field's declared dtype in its schema (#898)
- *(sdk)* Warn that the default base image will change (#905)
- Added gpu-transport CLI parameter (#927)
- Add check_gradients endpoint and Tesseract.check_gradients (#912)
- Add an experimental nixl GPU transport that keeps GPU arrays on the device across hosts (#723)
- *(sdk)* Pin Python 3.11 for container builds on the default base image (#908)
- *(sdk)* Offer base_image and python_version pins in tesseract init, commented out (#909)
- Let a served Tesseract enable several GPU transports at once (#925)

### Bug Fixes

- *(runtime)* Let the finite difference helpers take an apply that returns a dict (#852)
- *(runtime)* Let apply return an output model that has computed fields (#855)
- Match only the root pyproject.toml in the update-uv-env hook (#861)
- *(runtime)* Keep the JAX VJP cache apart for each apply function (#854)
- *(runtime)* Set values inside tuples at a path (#853)
- Point HTTP 500 errors to server logs and debug mode (#846)
- *(sdk)* Leave the caller's environment dict untouched (#862)
- *(runtime)* Let a NaN scalar match NaN in regression tests (#864)
- *(runtime)* Keep the protocol on remote glob matches (#865)
- *(runtime)* Read --input-path=DIR before importing the Tesseract API (#866)
- *(runtime)* Pass CLI config to the workers of serve --num-workers (#863)
- *(runtime)* Let a served Tesseract print non-ASCII text on Windows (#833)
- *(sdk)* Add http:// to a host:port URL in from_url (#869)
- *(sdk)* Keep continued lines and drop comments when staging requirements (#870)
- *(sdk)* Give Tesseracts served with network="host" a reachable URL (#868)
- *(runtime)* Find built-in GPU transports when the first calls run concurrently (#859)
- *(runtime)* Make `tesseract-runtime --debug` wait for a debugger in one-shot commands (#849)
- *(sdk)* Resolve InputPath/OutputPath against in-process Tesseract's own paths (#881)
- *(runtime)* Stop leaking sys.path to subprocesses via PYTHONPATH (#885)
- *(sdk)* Report a 422 whose body is not a Pydantic error list (#887)
- *(sdk)* Report a port with two dashes as a usage error (#891)
- Use a valid dtype in the univariate examples' abstract_eval (#897)
- *(sdk)* Include the end port of a --port range (#892)
- Show a clean error when tesseract init would overwrite files (#896)
- *(sdk)* Create missing parents of --build-dir (#895)
- *(runtime)* Add https:// to a host:port MLflow URI (#893)
- *(sdk)* Reject a trailing newline in host credentials (#894)
- *(sdk)* Keep the environment marker of a local requirement in tesseract build (#918)
- *(sdk)* Accept a null cli_config in a test spec for tesseract run test (#919)
- *(runtime)* Keep NamedTuples and reject other output containers in the JAX VJP cache (#886)
- *(runtime)* Only advertise GPU transports the runtime can use (#882)
- *(sdk)* Stage an editable local requirement (-e ./pkg) in tesseract build (#916)
- *(runtime)* [**breaking**] Accept only letters, digits, '-' and '_' in a run_id (#915)
- *(sdk)* Don't let a lockfile's requires-python change from_source's Python (#931)
- *(runtime)* Resolve relative binrefs of a LazySequence loaded from a URL glob (#917)
- *(runtime)* Replace default_factory array defaults with ShapeDType in abstract eval schema (#913)
- Concurrent first GPU calls, log streaming output, and interrupted docker builds (and unflake tests) (#930)
- Support len() on device arrays and use shapes in GPU examples (#936)

### Documentation

- Lead with `from_source` instead of Docker, add a gradient-checking guide and project gallery (#821)
- Add a `cuda_ipc` GPU transport how-to and a "Tesseract is now GPU-native" blog post (#791)
- Improve search and link previews of the landing page, fix blog posts overflowing on mobile (#884)
- *(runtime)* Describe when tesseract-jax hits the VJP cache (#941)
- Fetch git tags on Read the Docs so latest shows the right version (#946)

### Performance

- Improve podman runtime (#826)
- *(runtime)* Skip zero tangents in finite_difference_jvp (#873)
- *(runtime)* Cut the per-call overhead of the JAX recipe's VJP cache (#860)

### Testing

- Check SDK and runtime versions against each other in CI (#874)
- Check advertised capabilities by release in compat tests (#940)
- Copy only the dummy Tesseract's own files into each test (#945)

## [1.15.0] - 2026-10-15

### Features

- *(sdk)* Drop conda base image requirement and shrink built images (#803)
- *(sdk)* Unify input array encoding and decouple binref from output format (#795)
- *(runtime)* Forward on-disk binrefs through Array fields via BinrefArray (#743)
- [**breaking**] Negotiate compression and GPU transport per request via the Accept header (#805)
- [**breaking**] Auto-resolve a GPU transport that works between client and server, and make cuda_ipc safe for concurrent calls (#829)

### Bug Fixes

- *(runtime)* Convert array defaults to ShapeDType in abstract_eval schema (#796)
- *(runtime)* Look up dict keys before attributes in gradient paths (#810)
- Convert non-native byte order arrays before base64 and binref encoding (#811)
- *(runtime)* Match whole field name when resolving gradient paths (#814)
- *(runtime)* Convert recipe inputs to framework arrays (#802)
- *(runtime)* Skip absent optional leaves when expanding gradient paths (#812)
- *(runtime)* Accept any abstract_eval as eval_fn in jacobian_from_vjp (#815)
- *(runtime)* Correct expected Jacobian shape when input or output shape is Ellipsis (#822)
- *(runtime)* Accept PyTorch CUDA tensors in Jacobian result validation (#825)
- *(sdk)* Remove the serve log on Windows when a Tesseract is removed (#831)
- *(runtime)* Report invalid inputs to a JVP request instead of crashing (#835)
- *(runtime)* Match gradient paths in full, not anywhere in the string (#836)
- *(sdk)* Decode only what the server marks as an array (#837)
- *(sdk)* Read and write a Tesseract's files as UTF-8 on every platform (#832)
- *(runtime)* Write the metrics file as UTF-8 on every platform (#834)
- *(sdk)* Pass the config's name, version and description to `from_source` Tesseracts (#841)
- Show videos in forum mirrors of blog posts and stay within the forum's topic rate limit (#848)

### Refactor

- Drop DLPack detection from GPU transports, since JAX exposes CAI (#804)
- Tidy follow-ups to per-request encoding and cuda_ipc pools (#828)

### Documentation

- Hackathon winners blog announcement (#809)
- Run tutorial snippets as end-to-end tests and fix stale examples (#820)
- Mirror blog posts and release notes to the forum as comment threads, fine-tune forum positioning (#792)

### Performance

- *(runtime)* Cut overhead when using cuda_ipc (#806)
- *(runtime)* Key the JAX VJP cache by an on-device fingerprint for all arrays (#830)

## [1.14.0] - 2026-09-25

### Features

- Add `Tesseract.from_source` to serve a Tesseract a separate subprocess without a container (#669)
- Install dependencies from a PEP 751 lockfile (#767)
- Machine readable output flag for tesseract list (#780)
- Expose `LocalClient.api_module` (#785)
- *(sdk)* Build environments for from_source automatically (#762)
- *(sdk)* Expose `Tesseract.supported_device_transports` (#793)

### Bug Fixes

- *(runtime)* Let a signed integer reach an unsigned field (#769)
- Reset runtime config before each in-process Tesseract instance (#703)
- Coerce abstract_eval input avals to the schema dtype (#772)
- Confine json+binref buffer references to output_path (#783)
- *(runtime)* Identify TesseractReference port in OpenAPI schema (#777)
- Accept DLPack CUDA arrays (e.g. JAX) in GPU transports (#781)
- *(runtime)* Apply configured compression in serve endpoints (#789)

### Refactor

- *(sdk)* Make deprecation tombstones time-based (#764)

### Documentation

- Fix broken 'Learn more' links in README (#774)

## [1.13.0] - 2026-09-16

### Features

- Let a Tesseract be given longer to start, and dispose of one that never does (#696)
- Advertise the accepted output formats in the OpenAPI schema (#732)
- Let both packages be run as modules (#719)
- [**breaking**] Split CPU array encoding from GPU transport by introducing separate `gpu_transport` knobs (#737)
- *(runtime)* Accept a per-input eps in check-gradients (#713)
- *(runtime)* Sample VJP outputs in check-gradients (#739)
- *(runtime)* Serialize TesseractReference outputs (#725) (#742)
- *(runtime)* Accept a per-input eps in the finite-difference helpers (#712)

### Bug Fixes

- *(runtime)* Stop advertising negative list indices in gradient path patterns (#700)
- *(runtime)* Advertise every dict key the path resolver can reach (#707)
- *(runtime)* Serialize stdio redirection across overlapping runs (#710)
- *(runtime)* Find wheel-installed libcudart for cuda_ipc decode (#716)
- *(sdk)* Recognise Podman machine's wording for a taken host port (#733)
- *(runtime)* Answer an unsupported Accept format with 406, not 500; accept more valid header formats (#728)
- *(runtime)* Clear the sticky CUDA error from a failed IPC handle export (#727)
- *(sdk)* Stop leaking a container when a port publish collides (#721)
- *(runtime)* Reject input values that do not fit the declared dtype (#730)
- Build Tesseracts on base images that set UV_SYSTEM_PYTHON (#750)
- *(runtime)* Allow empty (zero-length) arrays through encoding (#760)
- Make sure `Tesseract.close` also ends open http sessions (#761)

### Refactor

- Give `Container` a live `is_running` method, and lift the serving primitives out of engine.py (#693)
- *(runtime)* Isolate CUDA access in a standalone cuda library module (#736)
- *(runtime)* Introduce a pluggable device-transport interface (#722)
- [**breaking**] Remove deprecations scheduled for 1.13.0 (#765)

### Documentation

- Remove Tesseract Hackathon 2026 banner from landing page (#735)
- Make "View on GitHub" links track the build ref (#752)

## [1.12.0] - 2026-08-28

### Features

- Add debug mode to one-shot commands (#631)
- Make the debugpy address configurable (#663)
- *(sdk)* Add deprecation tombstone registry (#681)
- Add `json+cuda_ipc` array encoding for GPU-direct tensor transfer (#588)
- Add shared memory tooling, docs, and example for fast same-machine IPC on Linux (#664)
- Add yaml schema for tesseract_config.yaml, ready for integration with SchemaStore (#683)
- Secret handling for private dependencies + more configurability of the build process (#680)

### Bug Fixes

- Get rid of hardcoded ports in run_tesseract's debug logic (#657)
- Run the console scripts under test, not whichever are on PATH (#662)
- *(runtime)* Compare VJP cache keys, and don't trace non-JAX inputs (#667)
- *(sdk)* Pin uv image to target platform for cross-arch builds (#686)
- *(runtime)* Skip absent optional containers when expanding paths (#689)
- Config parsing with string fallbacks (#679)
- *(sdk)* Purge auto-created output tempdirs on garbage collection (#685)

### Documentation

- Refactor according to Diátaxis, eliminate .html suffixes (#655)
- Add Bayesian inference via NumPyro demo (#628)
- Add hackathon banner (#653)
- Set runtime license (#659)
- Fix dead links and broken images throughout docs (#661)
- Blog post on cookiecutter-tesseract announcement (#665)
- Add multiphysics demo (#627)

### Performance

- *(runtime)* Sweep the VJP once per path pair in check-gradients (#688)

### Testing

- *(runtime)* Cover the gradient fallbacks with more than one key (#701)

## [1.11.0] - 2026-07-23

### Features

- Add optional lz4 compression support for arrays passed via `base64` or `binref` encoding (#579)

### Bug Fixes

- Squash all requirement handling bugs (#644)
- Random port binding collisions (#649)

### Documentation

- Replace sphinx-click with sphinxcontrib-typer (#634)
- Add learned closure demo, add T-torch to landing page + docs (#626)
- Add enzyme integration demo + blog post (#542)
- Add pipeline guide and document `tesseract run test` (#642)

## [1.10.0] - 2026-06-17

### Features

- Make Python version configurable (#592)
- Add `inherit_base_image_packages` flag to tesseract_config.yaml (#600)
- Reduce boilerplate in JAX recipe, add experimental VJP cache (#577)

### Bug Fixes

- Force building for the current arch when platform is set to native (#615)

## [1.9.0] - 2026-05-27

### Features

- Add `env:` section to `tesseract_config.yaml` to allow setting environment variables in built Tesseracts (#591)
- Add `timeout` parameter to Python API functions (#597)
- Add `tesseract serve --skip-health-check` argument (#596)
- Add `Tesseract.container_info` to expose information about running containers in Python API (#601)
- Explicitly export IO schema field order (#595)

### Bug Fixes

- Better support for foreign arrays (like torch tensors) in Python API (#587)
- Always become root at the start of docker builds (#598)
- Add `click` to base install dependencies (#610)

### Documentation

- Add new landing page for Tesseract ecosystem (#562)
- Add Tesseract Blog (#549)

### Testing

- Rewrite stale-keepalive retry test without real socket dependence (#611)

## [1.8.2] - 2026-05-06

### Bug Fixes

- Mark InputPath/OutputPath fields with format: "path" in JSON schema (#583)

## [1.8.1] - 2026-05-05

### Bug Fixes

- Bug when using chdir with OutputPath (#578)
- OutputFileReference validation was broken (#581)

### Documentation

- Move unclickable GH links to example subpages (#570)

## [1.8.0] - 2026-04-22

### Features

- Allow `*PathReference`s in apply schemas (#555)
- Add native windows support (#559)

### Bug Fixes

- Support Python 3.14 (#388)

### Documentation

- Add matlab example (#560)

## [1.7.0] - 2026-04-17

### Features

- Automatically create network specified via --network option if it does not exist (#544)

### Bug Fixes

- Don't hard wrap tracebacks (#539)
- False-positive 'image not found' errors when docker is in resource saving mode (#535)
- Resource leak when using `TesseractReference` + more fault tolerance when HTTP sessions time out (#543)
- Make logging from subprocesses more reliable (#551)

### Refactor

- Thread live logging through `logger.info` instead of printing directly to stderr (#536)

### Documentation

- Add performance guide (#508)
- Document how to use `tesseract serve --network` parameter (#530)
- Update rocket fin example to recent versions of Tesseract (#541)

## [1.6.0] - 2026-03-19

### Features

- Add experimental finite difference functionality for auto-generated AD endpoints (#469)
- Issue mega sprint - allow package_data outside root, cli alias `tesseract-core`, flags to pass arguments to `docker run` and `tesseract runtime`, `json+binref` support in SDK, better support for `tesseract serve --network host` (#491)
- Add gradient fallback helpers (`tesseract_core.runtime.experimental.vjp_from_jacobian`, ...) for deriving AD endpoints from each other (#511)
- Add optional metadata field in tesseract_config.yaml (#523)

### Bug Fixes

- Remove fixed 100ms runtime overhead for every call (#485)
- Reduce performance overhead, especially in array encoding/decoding (#522)
- Rendering of custom validation errors over HTTP (#534)

### Documentation

- Editing and restructuring of docs, README, and landing page (#510)
- More restructurings and polish (#529)

## [1.5.1] - 2026-03-09

### Bug Fixes

- Add missing dep, test default install (no extras) + basic usage on CI (#514)

## [1.5.0] - 2026-03-05

### Features

- Deprecate `Tesseract(url)` constructor in favor of `Tesseract.from_url` (#486)
- Add live streaming of logs (#482)
- Validation of (co)tangents (#493)
- Add profile and trace mode, plus debugging guide (#484)

### Bug Fixes

- Better multiprocessing support from within `tesseract_api.py` (#488)
- Ensure deprecration warning is actually visible (#487)
- Ensure $HOME is set in Tesseracts and has appropriate permissions (#490)
- Relax permissions on `/tmp` inside Tesseracts after build-time check (#506)

### Refactor

- Simplify runtime dependency handling (#495)
- Make `stream_logs` a constructor-level parameter in Python SDK (#509)

### Documentation

- Add Fortran heat equation example (#477)
- Tesseract init doesn't prompt if name not provided (#501)
- Documentation mega issue sprint (#492)

## [1.4.0] - 2026-02-20

### Features

- Add better validation errors (#471)
- Add new `test` command to `tesseract run` and `tesseract-runtime` to support regression testing (#411)

### Bug Fixes

- Use libnss_wrapper instead of addmeplease to create a home for any uid:gid specified at runtime (#476)

## [1.3.0] - 2026-01-08

### Features

- *(sdk)* Change default Python SDK `output_format` to b64 for performance reasons (#422)
- Add ability to specify mlflow tag for tesseract (#426)
- Remove unused tesseract-dir option and fixture (#436)
- Expose docker memory limit to CLI and Python API (#429)
- Add mlflow as default (#428)

### Bug Fixes

- Add port to serve command in multi-helloworld readme (#421)
- Reachability check uses mlflow username/password if provided (#416)
- Use mlflow env variables directly for mlflow auth (#434)
- Ensure container users always exist (#427)
- Allow `RootModel`s in apply schema endpoints (#440)

### Documentation

- Point SI definition to pasteurlabs technology (#413)
- Add mlflow auth information to docs (#417)
- Update docstring and tesseract input/output handling (#412)

## [1.2.0] - 2025-12-04

### Features

- Add /tesseract to PYTHONPATH, similar to native execution (#372)
- Add example for differentiable quadratic programming (QP) solver (#345)
- Ensure modules next to tesseract_api.py can always be imported (#400)
- Adding SpaceClaim/PyMAPDL Tesseract example and docs (#403)

### Bug Fixes

- Change docs to recommend mlflow-data volume mount as rw (#379)
- Pin Python to <3.14 to resolve docs build failure (#390)
- Switch MLflow tests from deprecated file backend to sqlite (#389)
- Catch identical mounted volumes (#337)
- Remove user creation logic, set `HOME` env var instead (#393)
- Ensure log messages aren't lost when application exits (#392)

### Refactor

- [**breaking**] Replace python 3.9 with 3.10 as oldest supported version (#401)

### Documentation

- Ansys shapeopt showcase (#404)
- Add Ansys Fluent QoI-based workflow example (#399)
- Update showcase READMEs to reflect + link to forum posts (#405)
- Add open-source alternative to Ansys-based shapeopt to showcase folder (#408)
- Fix Tesseract names in open source shapeopt showcase (#409)

## [1.1.1] - 2025-10-15

### Bug Fixes

- Create tesseract user and group (#369)
- Avoid a potential feedback loop in output redirection (#367)

## [1.1.0] - 2025-09-12

### Features

- Add run_id parameter to Tesseract.apply and friends (#352)
- Add pydantic type making other Tesseracts callable (needed for HOTs) (#343)

### Bug Fixes

- Require name and version to be non-empty in TesseractConfig (#336)
- Strip trailing slash from URL's passed to Tesseract HTTP client (#340)
- Handling of tree_transforms edge cases (#331)
- *(sdk)* Cast sets to tuples in Pytorch template when used as positional args (#347)
- Use host port as api port (#330)
- Allow digits in the pre-release semver tag (#355)

### Refactor

- [**breaking**] Use uv to install python virtual env (#353)

### Testing

- Runtime/file_interactions unit tests (#338)

## [1.0.0] - 2025-08-08

### Features

- [**breaking**] Automatically redirect stdout + stderr to logfile within Tesseract endpoints (#265)
- Add e2e tests for MPA (both file and MLflow backend) (#277)
- [**breaking**] Use `version` from `tesseract_config.yaml` as default Docker image tag (#267)
- Add network argument to `tesseract serve` (#285)
- Improved IDE type hints for array annotations (#291)
- Add --network-alias option (#297)
- Improve healthcheck after serve, add restart policy (#296)
- Add hot example (#288)
- Add network args to from_image (#299)
- Add `--output-path` to serve (#295)
- [**breaking**] Drop msgpack support (#303)
- Introduce job ID to control the location of output logs / artifacts (#314)
- Also print text logs to stderr (#311)
- Add experimental `require_file` function to mark externally mounted files as required at runtime  (#261)

### Bug Fixes

- Move private pip imports into relevant func scope (#292)
- Correct error message on use of T created via from_image (#298)
- Ensure signature consistency between `engine.serve` and `Tesseract.from_image` (#302)
- Exclude broken version of setuptools-scm (#312)
- Use TESSERACT_MLFLOW_TRACKING_URI instead of MLFLOW_TRACKING_URI (#313)
- Make `tesseract serve --output-format` behave as expected (#307)
- Test that LogPipe implementations do not diverge (#316)
- Use `--input-path`/`--output-path` as `base_dir` in `json+binref` encoder (#304)
- Bring back CLI option shorthands (#323)
- Ensure .dockerignore is observed to avoid copying large amounts of data to build contexts (#218) (#321)
- Change location of mlruns when TESSERACT_MLFLOW_TRACKING_URI is a relative path (#325)

### Refactor

- [**breaking**] Remove ability to serve multiple tesseracts / docker compose (#286)
- Overhaul all clis (#301)
- [**breaking**] Remove input-schema and output-schema endpoints (#308)
- Transpose folder structure (#318)

### Documentation

- Add link to pre-commit library (#327)
- Document how to use Tesseract via SLURM on HPC clusters (#320)
- Add Documentation for podman usage via TESSERACT_DOCKER_EXECUTABLE (#324)

## [0.10.2] - 2025-07-21

### Bug Fixes

- Fix + test for missing deps in pip install test (#278)

## [0.10.1] - 2025-07-21

### Features

- Add --input-path to tesseract cli and TESSERACT_INPUT_PATH to runtime (#249)
- Introduce logging metrics, parameters and artifacts to file or MLflow (#229)
- Add top-level description field to OAS (#268)

### Bug Fixes

- Ensure tracebacks are always propagated through Python client (#228)
- Ensure default workdir is writable (#263)
- Tesseract-runtime default io paths (#266)
- Add volume statements to dockerfile to ensure logs / metrics / data are always written to a volume (#270)
- Add tests for MLflow backend using MLflow's capabillity to write to file (#271)
- Bug in volume error handling (#272)

### Refactor

- Use RuntimeConfig for --input-path/--output-path (#264)

### Documentation

- Fix docstring on metrics example (#269)

## [0.10.0] - 2025-07-11

### Features

- *(sdk)* Expose no compose in Python API (#223)
- [**breaking**] Enable remote debugging (#184)
- Add --service-names argument to `tesseract serve` so served Tesseracts can be reached by name (#206)
- Allow skipping checks by passing `--skip-checks` flag to the tesseract build command (#233)
- Add Volume class to docker client and --user flag to cli (#241)
- Pass env variables through `tesseract run` and `tesseract serve` (#250)
- Allow to run T containers as any user, for better volume permission handling (#253)

### Bug Fixes

- Fix teardown command crashing for wrong proj ID (#207)
- Add FileNotFoundError to docker info (#215)
- Gracefully exit when Docker executable not found (#216)
- "docker buildx build requires exactly 1 argument" error when using `tesseract build --forward-ssh-agent` (#231)
- Remove zip(strict=True) for py39 support (#227)
- Allow to set all configs via `tesseract build --config-override` (#239)
- Add environment to no_compose (#257)

### Documentation

- Add in data assimilation tutorial and refactor example gallery (#200)
- Remove reference to Hessian matrices (#221)
- New user usability improvements (#226)
- Fine-tune onboarding experience (#243)

## [0.9.1] - 2025-06-05

### Features

- *(cli)* Add serve --no-compose and other missing cli options (#161)
- *(sdk)* Make docker executable and build args configurable (#162)
- More comprehensive validation of input and output schema during `tesseract-runtime check` (#170)
- Add ability to configure host IP during `tesseract serve` (#185)

### Bug Fixes

- Add new cleanup fixture to track docker assets that need to be cleaned up (#129)
- Some validation errors do not get piped through the python client (#152)
- Podman compatibility and testing (#142)
- Apidoc CLI call used container ID in place of container object to retrieve host port (#172)
- Overhaul docker client for better podman compatibility and better error handling (#178)
- Sanitize all config fields passed as envvars to dockerfile (#187)

### Documentation

- Updated diagram on tesseract interfaces (#150)
- Tesseract Example Gallery (#149)
- Remove how-to guides froms sidebar (#177)

## [0.9.0] - 2025-05-02

### Features

- [**breaking**] Remove docker_py usage in favor of custom client that uses Docker CLI (#33)
- *(sdk)* Allow users to serve Tesseracts using multiple worker processes (#135)

### Documentation

- Update quickstart (#144)

## [0.8.5] - 2025-04-24

### Bug Fixes

- Fixed typos in jax recipe (#134)
- *(sdk)* Various improvements to SDK UX (#136)

## [0.8.4] - 2025-04-17

### Features

- Allow creating tesseract objects from python modules (#122)
- Also allow passing an imported module to Tesseract.from_tesseract_api (#130)

## [0.8.3] - 2025-04-14

### Bug Fixes

- Fix Tesseract SDK decoding and error handling (#123)

## [0.8.2] - 2025-04-11

### Features

- Add requirement provider config to build Tesseracts from conda env specs (#54)
- Introduce debug mode for served Tesseracts to propagate tracebacks to clients (#111)

### Bug Fixes

- Ensure Ubuntu-based base images work as expected; change default to vanilla Debian (#115)
- Enable users to opt-in to allowing extra fields in Tesseract schemas by setting `extra="allow"` (#117)
- Meshstats `abstract_eval` (#120)

## [0.8.1] - 2025-03-28

### Bug Fixes

- Pydantic 2.11.0 compatibility (hotfix) (#106)

## [0.8.0] - 2025-03-27

### Features

- Implement check_gradients runtime command (#72)
- [**breaking**] Validate endpoint argument names before building (#95)

### Bug Fixes

- OpenAPI schema failure for differentiable arrays with unknown shape (#100)
- Prevent silent conversion of float array to int (#96)
- Use fixed uid/gid 5000:5000 for all tesseracts (#102)
- Use uid 1000 instead of 5000 (#104)

### Refactor

- Unpack endpoint payload (#80)

### Documentation

- Dependencies and user privileges (#91)

## [0.7.4] - 2025-03-20

### Features

- Friendlier error messages when input validation fails (#71)
- Pytorch initialize template (#53)
- Add `diffable` field to input/output json schemas (#82)
- Add stdout output for tesseract build (#87)

### Documentation

- Various docs nits + UX fixes (#85)

## [0.7.3] - 2025-03-13

### Features

- Raise proper error (`ValidationError`) for invalid inputs (#67)
- Add `abstract_eval` method to `tesseract_core.Tesseract` (#76)

### Bug Fixes

- Jax template now uses equinox `filter_jit` to allow non-array inputs (#56)
- Added pip as dependency (#58)
- Issue #74 (#75)

### Documentation

- Updated comments in jax recipe and docs on Differentiable flag (#65)

## [0.7.2] - 2025-02-27

### Bug Fixes

- Validate ShapeDType in abstract-eval schemas (#40)
- Resolve paths before passing volumes to docker (#48)
- Dangling Tesseracts in e2e tests (#51)
- Sanitize error output (#52)

### Documentation

- Python API for Julia example (#37)
- Fix links again (#49)

## [0.7.1] - 2025-02-26

### Bug Fixes

- Address issues in installing and first steps with Tesseract (#30)

## [0.7.0] - 2025-02-25

### Refactor

- Remove LocalClient and use HTTPClient for local Tesseracts as well (#27)

### Documentation

- Python API for PyTorch example (#24)
- Fix RBF fitting example (#25)

<!-- generated by git-cliff -->
