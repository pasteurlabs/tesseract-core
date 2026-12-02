---
og:title: "Security considerations"
og:description: "What Tesseract does and doesn't protect against when you build, run, serve, and call Tesseracts."
---

# Security considerations

A Tesseract should be simply be thought of as a form of code. Building or running one gives that code the same access to your machine as any other program you run. Containerisation provides portability not failsafe sandboxing, and a served Tesseract doesn't check who is calling it, so access control has to come from the network or a proxy in front of it.

## Best practices

- **Don't build Tesseracts from source you don't trust.** `tesseract build` installs whatever the requirements file lists, runs `custom_build_steps`, and pulls the configured `base_image`. Treat it like `docker build` on an untrusted Dockerfile.
- **Don't execute Tesseracts you don't trust.** Whether running direct from source (`Tesseract.from_source`, `Tesseract.from_tesseract_api`, `tesseract-runtime ...`) or from an image (`tesseract run`, `tesseract serve`, and `Tesseract.from_image`), Tesseracts can run arbitrary code on your machine. 
- **Don't serve on a public IP address unless something else limits who can connect.** `tesseract serve` binds to `127.0.0.1` by default, with is reachable only from the local machine. This is not the case when passing for example `--host-ip 0.0.0.0`, which opens the Tesseract to the entire network. To limit access, use a firewall, VPN, or authenticating reverse proxy.

## Don't assume

- **That the container is a sandbox.** It's an ordinary Docker container, run as your user with host directories mounted. If you need isolation, harden it yourself.
- **That a served Tesseract is safe from its clients.** The runtime validates requests against the Tesseract's schemas, and that's all it does. It doesn't limit request size or rate. A `json+binref` input can point at an absolute path or a URL, so a client can make the server read any file the container can access, or fetch any URL the server can reach. Code in `tesseract_api.py` that interprets inputs (paths, expressions, shell commands) is exposed to every client.
- **That a server is a Tesseract because it looks like one.** Any server can imitate the Tesseract API, and `Tesseract.from_url` can't tell the difference. Treat what a server returns like any other untrusted HTTP response, and only connect to servers you trust.
