# Deploying Tesseracts

Tesseracts built via `tesseract build` are standard Docker images, so they can be shared, pushed, pulled, and deployed like any other container.

Containerized Tesseracts do not inherit the host's environment; pass any required variables explicitly (for example with `docker run -e KEY=VALUE` or `tesseract serve --env KEY=VALUE`), or declare them under `env:` in `tesseract_config.yaml` (see {ref}`environment-variables`).

```{warning}
A served Tesseract doesn't check who is calling it: anyone who can reach its port can call every endpoint. Restrict access with your network (firewall, VPN) or an authenticating reverse proxy. See {doc}`/content/concepts/security`.
```

## Using Docker tools

Built Tesseracts are Docker images named after the Tesseract. Standard Docker commands work directly:

```bash
# Invoke a Tesseract via `docker run`
$ docker run vectoradd apply --help
Usage: tesseract-runtime apply [OPTIONS] {payload}

 Apply the Tesseract to the input data.

 Multiplies a vector `a` by `s`, and sums the result to `b`.
 ...
```

```bash
# Push a Tesseract to a container registry
$ docker push vectoradd
...
```

```bash
# Pull a Tesseract from a container registry
$ docker pull mytesseract
...
```

```bash
# Save a pre-built Tesseract image to a tar file
$ docker image save vectoradd -o vectoradd.tar
...
```

```bash
# Spawn a Tesseract server
$ docker run vectoradd serve
...
```

This gives you fine-grained control over Tesseract images and lets you use any container-aware tooling.

```{tip}
Since `podman` has a `docker`-compatible CLI, all commands above work with `podman` as well.
```

## Example: Deploying on [Azure Virtual Machines](https://azure.microsoft.com/en-us/products/virtual-machines)

```{note}
This example assumes you have an Azure account and are familiar with cloud infrastructure. Using Azure VMs is just one of many deployment options. Cloud resources may incur costs.
```

The general process:

1. Push the Tesseract image to Azure Container Registry.
2. Create a virtual machine.
3. Install Docker on the VM.
4. (Optional) Install NVIDIA drivers and the CUDA toolkit.
5. Pull the Tesseract image on the VM.
6. Start the container via `docker run serve`, listening on port `8000`.

A reference script is available here: {download}`create-vm-azure.sh </downloads/create-vm-azure.sh>`.

```{warning}
This script contains placeholders and will not work out of the box. It assumes you have a resource group, VNet, Subnet, and Azure Container Registry already configured.
```

Populate the variables at the top of the script and run it:

```console
$ bash create-vm-azure.sh vectoradd:latest
```

The script assumes Docker is installed locally and authenticated to your Azure Container Registry:

```console
$ az login
$ az acr login --name <registry-name>
```

(running-without-containers)=

## Deploying without a container engine

If no container engine is available, serve the Tesseract from its source with `tesseract from-source /path/to/tesseract serve`. It builds the Tesseract's environment on the host (its requirements plus the Tesseract runtime, which needs [uv](https://docs.astral.sh/uv/) or, for conda Tesseracts, conda) and serves it with the same server that runs inside Tesseract containers. It provides the same functionality as `tesseract serve` and `docker run myimage serve`, and can be queried the same way (e.g., with `curl` or via [`Tesseract.from_url`](#Tesseract.from_url) in the Python SDK):

```bash
$ tesseract from-source /path/to/tesseract serve --host 0.0.0.0 --port 8000
```

Unlike `tesseract serve`, it runs in the foreground until stopped. Where the machine that serves the Tesseract has no network access, as on many HPC compute nodes, build the environment beforehand with `tesseract build-venv /path/to/tesseract` (e.g., on a login node), and pass `--no-sync` so that serving never tries to build it.

The server supports the same endpoints and options as containerized Tesseracts. Run `tesseract from-source /path/to/tesseract serve --help` for details. To view a Tesseract's API docs in your browser, run `tesseract from-source /path/to/tesseract apidoc`.
