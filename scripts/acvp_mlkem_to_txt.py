"""Usage: acvp_mlkem_to_txt.py KEYGEN_JSON ENCAPDECAP_JSON OUT_TXT (ACVP internalProjection.json files)."""
import json, sys
kg = json.load(open(sys.argv[1])); ed = json.load(open(sys.argv[2]))
out = ["# ML-KEM-768 vectors from NIST ACVP-Server gen-val/json-files (FIPS 203),",
       "# ML-KEM-keyGen-FIPS203 and ML-KEM-encapDecap-FIPS203 internalProjection.json, master, fetched 2026-12-15.",
       "# Converted by scripts/acvp_mlkem_to_txt.py; only the ML-KEM-768 groups are kept.", ""]
for g in kg['testGroups']:
    if g['parameterSet'] != 'ML-KEM-768': continue
    for t in g['tests']:
        out += ["[keyGen]", f"tcId = {t['tcId']}", f"d = {t['d']}", f"z = {t['z']}", f"ek = {t['ek']}", f"dk = {t['dk']}", ""]
for g in ed['testGroups']:
    if g['parameterSet'] != 'ML-KEM-768': continue
    fn = g['function']
    for t in g['tests']:
        rec = [f"[{fn}]", f"function = {fn}", f"tcId = {t['tcId']}"]
        if 'testPassed' in t: rec.append(f"passed = {'1' if t['testPassed'] else '0'}")
        for k in ['ek','dk','c','k','m']:
            if k in t and t[k]: rec.append(f"{k} = {t[k]}")
        out += rec + [""]
open(sys.argv[3],'w').write("\n".join(out))
