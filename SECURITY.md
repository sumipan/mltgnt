# Security Policy

## Reporting a Vulnerability

Do not disclose security vulnerabilities in public issues, pull requests, or discussions. Report them privately using the "Report a vulnerability" button on this repository's [Security tab](https://github.com/sumipan/mltgnt/security/advisories/new) (GitHub private vulnerability reporting).

## Supported Versions

Only the latest release (git tags; see [GitHub releases](https://github.com/sumipan/mltgnt/releases)) receives security fixes.

## Response Time

The maintainer aims to send a first reply within 7 days.
## Deployment notes

- The default tools (`find`, `git`, `rm`, and the others in `_DEFAULT_FILE_TOOLS`) are allowed for every persona, also one with `skills: []`. `find -exec` and git aliases or hooks can start any program, and `rm` can delete files. The skill list is not a sandbox: run the host under an account and in a directory where those commands are acceptable.
- Web chat (`mltgnt.media.webchat.app`) has no authentication and trusts `author` from the request body. Do not make it reachable beyond the local machine (the default host is `127.0.0.1`) unless an authenticating layer sits in front of it.
