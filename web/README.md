# LensGuard Studio

The browser interface for LensGuard: the Label, Report, Dataset and Failures screens.
It is a React single-page app (Vite, TypeScript, Tailwind), and the `lensguard` Python
package serves it from the same local server as its JSON API.

Users never need Node: the Studio is built at release time into `../lensguard/static/`
and ships inside the wheel. You only need this folder to change the Studio itself.

## Develop

Requires Node and [pnpm](https://pnpm.io).

```sh
pnpm install
pnpm dev          # Vite dev server; /api is proxied to the LensGuard server on port 8420
```

In another terminal, run the server on a project so the Studio has data to show:

```sh
lensguard studio path/to/project --port 8420 --no-browser
```

## Check and build

```sh
pnpm test         # Vitest
pnpm lint         # oxlint
pnpm build        # type-checks, then writes the bundle to ../lensguard/static/
```

Conventions for contributors are in [AGENTS.md](AGENTS.md).
