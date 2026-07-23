// The single place any VITE_ env var is read.
//
// Nothing is required. The Studio and its API are one process on one port, so there is no
// base URL to configure and no key to hold — `lensguard studio` serves this bundle from
// the same origin it answers from, and Vite proxies /api to it in development.

export const env = {} as const
