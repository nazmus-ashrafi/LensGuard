// The anonymous owner_session_id. There is no login: identity is a UUID minted once
// in localStorage and passed as an argument to every GPU/data call that records a row,
// so real auth stays additive later (the backend has had the column since day one).

const KEY = "lensguard_owner_session_id"

export function getSessionId(): string {
  let id = localStorage.getItem(KEY)
  if (!id) {
    id = crypto.randomUUID()
    localStorage.setItem(KEY, id)
  }
  return id
}
