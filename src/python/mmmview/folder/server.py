"""The access key for a served dataset.

A port on a shared machine is open to everyone on that machine, so binding to
127.0.0.1 hides nothing on a cluster node. Each server makes a random key, the
link it prints carries the key, and opening the link sets a cookie. Requests
with neither are refused.

``$BROWSER URL`` puts the URL where other users can see it (the process list),
so the link mmmview opens itself carries a second key that works once.
"""

import hmac
import secrets
import urllib.parse


class Access:
    def __init__(self):
        self.key = secrets.token_urlsafe(24)          # in the printed link
        self._once = secrets.token_urlsafe(24)        # in the link opened here
        self._session = secrets.token_urlsafe(24)     # in the cookie
        # cookies ignore the port, so two servers reached through one
        # localhost need different names
        self._name = f"mmmview_{secrets.token_hex(4)}"

    def link(self, base, once=False):
        return f"{base}?key={self._once if once else self.key}"

    @property
    def cookie(self):
        return f"{self._name}={self._session}; Path=/; HttpOnly; SameSite=Lax"

    def has_cookie(self, header):
        for part in (header or "").split(";"):
            name, _, value = part.strip().partition("=")
            if name == self._name and _same(value, self._session):
                return True
        return False

    def redeem(self, target):
        """*target* without its key when the key is right, else None."""
        split = urllib.parse.urlsplit(target)
        pairs = urllib.parse.parse_qsl(split.query, keep_blank_values=True)
        given = [v for k, v in pairs if k == "key"]
        if not given:
            return None
        if self._once and _same(given[0], self._once):
            self._once = None
        elif not _same(given[0], self.key):
            return None
        rest = urllib.parse.urlencode([(k, v) for k, v in pairs if k != "key"])
        # one leading slash: "//host" in a Location header is another site
        return "/" + split.path.lstrip("/") + (f"?{rest}" if rest else "")


def _same(a, b):
    return hmac.compare_digest(a.encode(), b.encode())
