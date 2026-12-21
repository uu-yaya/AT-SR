"""#69 → #70 只读等价关系。只认可两端完整版本对象的规范摘要，实际成员仍逐件验封。"""

from ..inputs.acceptance import compare
from ..inputs.build import fingerprint

# 559b1d3 的同一旧版本会按公开登记投影至普通和含补充组两种新版。
# 旧 B 准备版本的单独兼容检查在 sor_stage.writeback_version。
PAIRS: dict[str, tuple[str, ...]] = {
    # blce
    "5918aaa349287073839b594d10e65e8fd6dc606125a7bd19b279f4f34a137b28": (
        "264d9c760b0b9b64398cc9f8460e90a13ddb37e5cf3a7898a04c5782874b1f37",
        "e656d38bae76e97cd1775ba7e78b49bb1676e47364030cb4b94a6ed3a3f141a8",
    ),
    # sweep
    "8f93f72a1b84e00514cc85264dbb97c6193979c0d840f6587efb4dea5e3fbda7": (
        "712da69423cb9f78a9c6b9c3b8ffd4f78fe944282228e5b9bfe751657b1ac44b",
    ),
    # writeback
    "0981f07c1dc67042d89b1349f92880eaacee502c198d6fa5d254915ecd663f05": (
        "2b0160dc9cd63b297e5d713da0f3490bc71b5405023ae1cf5b788b23193df734",
        "b5e296bd19e301391a6c4c2d690cbbc833e0cd22288f39af407de6735ff950e5",
    ),
    # topk
    "b37742242be20503fdf16397a648d9f7977424864650ef8feafa12cc0a41c3eb": (
        "254cf5e164a7631c16c66b2bf78eef90957b97810ed6445f8d936e6caef827f2",
    ),
    # limb
    "31f0ab8ab33f55bb61c32dd177b899134eb437fe37ade4ee1197064a3be58b14": (
        "67dbbe4aac32ca1195b72b013bdddb7681b54d5d4635a7d98b9956c810267fc0",
    ),
    # full
    "a08af45e25fc1fbfdf4073d528a8b3c132088abb6e60ab9fb3a45bdc40ab7c0e": (
        "5640fdda1319bca20cf50d2cf188ea4097e541dda64e8854ef629d356e7bbf1a",
    ),
    # retain
    "e5d5120c6777317d42cba90153baff4b6023913e0d53ecdb092e3c0779a06cbf": (
        "a7b93fbad17dce21ac132b62f963f5985c117a35b9ccab3a2b1b73cedb8ffeac",
    ),
}


def check(layer, recorded, current):
    if recorded != current and fingerprint(current) in PAIRS.get(
        fingerprint(recorded), ()
    ):
        return
    compare(layer + " version", recorded, current)
