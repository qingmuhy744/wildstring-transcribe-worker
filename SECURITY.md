# Security policy

## Supported versions

Security fixes target the latest release and the `main` branch.

## Reporting a vulnerability

Please use [GitHub private vulnerability reporting](https://github.com/qingmuhy744/wildstring-transcribe-worker/security/advisories/new) for suspected vulnerabilities. Include affected versions, reproduction steps, expected and observed behavior, and potential impact. Redact bearer tokens, private server URLs, and personal audio files from reports.

For a leaked worker token, revoke it immediately in the WildString server; removing it from working files does not remove it from Git history.

## Security boundaries

- Worker bearer tokens are scoped to transcription job lifecycle and job-scoped NAS audio fallback endpoints, and must never be forwarded to third-party podcast CDNs or cross-origin redirects.
- Transcript text, hotwords, and remote audio streams from RSS/CDN feeds are untrusted input.
- Only load trusted model weights (`OpenMOSS-Team/MOSS-Transcribe-Diarize`, `speechbrain/spkrec-ecapa-voxceleb`, or locally verified directories), as Transformers `trust_remote_code=True` executes model repository code.
