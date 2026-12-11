"""[IMPLEMENTED_SCAFFOLD] local-research-agent: Async Commit / Rollback / Cite-Check transactional guard."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")


@dataclass
class CiteCheckTransaction:
    """Transactional staging with DOI whitelist verification before commit."""

    allowed_dois: set[str]
    staged_patches: list[str] = field(default_factory=list)
    committed: bool = False

    def verify_citations(self, text: str) -> list[str]:
        found = DOI_RE.findall(text)
        return [d for d in found if d not in self.allowed_dois]

    async def commit_or_rollback(self, text: str) -> bool:
        await asyncio.sleep(0)
        unknown = self.verify_citations(text)
        if unknown:
            self.staged_patches.clear()
            self.committed = False
            return False
        self.committed = True
        return True


async def _smoke_async() -> None:
    tx_ok = CiteCheckTransaction(allowed_dois={"10.5281/zenodo.21211414"}, staged_patches=["patch1"])
    assert await tx_ok.commit_or_rollback("Verified dataset 10.5281/zenodo.21211414") is True
    assert tx_ok.committed is True

    tx_bad = CiteCheckTransaction(allowed_dois={"10.5281/zenodo.21211414"}, staged_patches=["patch2"])
    assert await tx_bad.commit_or_rollback("Unverified DOI 10.9999/fake.doi") is False
    assert tx_bad.committed is False and tx_bad.staged_patches == []
    print("TX_CITE_CHECK_SMOKE_OK")


if __name__ == "__main__":
    asyncio.run(_smoke_async())
