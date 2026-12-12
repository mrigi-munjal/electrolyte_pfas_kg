"""
Curated rules that keep PubChem name lookup away from strings it cannot
resolve safely. Used by salt_ontology_cleaning_with_source.py.

Why this exists (reviewer comments 11 and 12, December 2026): PubChem's
name search resolves an abbreviation against whatever domain owns those
letters, and the cleaner adopted the hit's IUPAC name unchecked. PEO is
the PDB ligand code for hydrogen peroxide, VC hit chloroethylene, IL and
SL hit dipeptides, HF and SN hit the elements hafnium and tin, and a
vendor synonym mapped "ambient temperature" to DBCO-PEG4-alcohol.

The rule:
- A chemical formula (LiF, LiNO3, Li2SO4, H2O) spells out its own
  structure, so it still goes to PubChem. Those hits were checked and
  are correct.
- An abbreviation (PEO, VC, FEC, KAc, LiX) does not. It is never sent to
  PubChem. It is resolved only by ABBREVIATION_OVERRIDES or allowed
  through by PUBCHEM_VERIFIED_ABBREVIATIONS, otherwise kept as written.
  Keeping it as written loses nothing: it is what the paper said, and it
  is never given a wrong identity.
- A generic, non-chemical word (liquid, ambient temperature, graphite)
  is never sent to PubChem.

Each entry was decided from the source paragraphs of the triples it
affects: the paper's own "full name (ABBR)" definition where one exists
("text"), otherwise the surrounding context ("context").
"""

import re

# All-caps letter strings are abbreviations even when they also parse as
# a formula: PubChem's *name* search reads HF as hafnium and CO as cobalt.
_ELEMENTS = set("""
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni
Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I
Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt
Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr D
""".split())


def is_formula(s: str) -> bool:
    """True if s is element symbols with counts, brackets, dots, charges."""
    letters = re.sub(r"[\d.()\[\]+\-·]", "", s)
    if not letters:
        return False
    toks = re.findall(r"[A-Z][a-z]?|[a-z]+", letters)
    return "".join(toks) == letters and all(t in _ELEMENTS for t in toks)


def is_abbreviation(s: str) -> bool:
    """A short single token that names a substance without spelling out
    its structure: all-caps letters (PEO, HF, ILs), or a mixed token
    with two or more capitals, or a digit, that is not a formula (LiX,
    PP13TFSI, 2-MeTHF). Abbreviations that happen to parse as a formula
    in mixed case (KAc = K + Ac) are caught by ABBREVIATION_OVERRIDES,
    which is checked first."""
    if re.search(r"\s", s) or len(s) > 10:
        return False
    if re.fullmatch(r"[A-Z]{2,}s?", s):
        return True
    n_upper = sum(ch.isupper() for ch in s)
    has_digit = any(ch.isdigit() for ch in s)
    if n_upper >= 2 or (n_upper >= 1 and has_digit):
        return not is_formula(s)
    return False


# Abbreviation -> canonical name. Where the spelled-out form already has a
# canonical name in the salt KG, the same string is used so the two merge.
ABBREVIATION_OVERRIDES = {
    # Reviewer 2's list (comment 12) and comment 11
    "PEO": "poly(ethylene oxide)",           # text; PubChem: hydrogen peroxide (PDB code)
    "VC": "1,3-dioxol-2-one",                # text: vinylene carbonate; PubChem: chloroethylene
    "FEC": "4-fluoro-1,3-dioxolan-2-one",    # text: fluoroethylene carbonate; PubChem: an iron porphyrin
    "SL": "sulfolane",                       # text; PubChem: Ser-Leu dipeptide
    "TMS": "sulfolane",                      # text: "sulfolane (TMS)", tetramethylene sulfone; PubChem: a stilbene
    "IL": "ionic liquid",                    # context: neat IL, lithium-IL solutions; PubChem: Ile-Leu dipeptide
    "ILs": "ionic liquids",                  # text; PubChem: unrelated pyrazole
    "PVA": "poly(vinyl alcohol)",            # text; PubChem: ethenol (the monomer)
    "PEG": "poly(ethylene glycol)",          # text; PubChem: ethylene glycol (the monomer)
    "HF": "hydrogen fluoride",               # text: hydrofluoric acid (HF); PubChem: hafnium
    "KAC": "potassium acetate",              # text: potassium acetate (KAc); PubChem: a quinoline drug
    "KAc": "potassium acetate",              # text
    # Further collisions found by the same screen
    "SN": "succinonitrile",                  # text; PubChem: tin
    "SCN": "succinonitrile",                 # text: succinonitrile (SCN), plasticizer; PubChem: thiocyanate
    "TMB": "trimethyl borate",               # text; PubChem: a benzidine
    "TTE": "1,1,2,2-tetrafluoroethyl 2,2,3,3-tetrafluoropropyl ether",  # text; PubChem: a nucleotide
    "PUA": "polyurethane acrylate",          # text; PubChem: a dinucleotide
    "PEC": "poly(ethylene carbonate)",       # text; PubChem: an amino acid
    "VEC": "vinyl ethylene carbonate",       # text; PubChem: a hippurate ester
    "PVP": "poly(vinylpyrrolidone)",         # context; PubChem: 1-vinyl-2-pyrrolidone (the monomer)
    "PEGMEM": "poly(ethylene glycol) methyl ether methacrylate",  # text; PubChem: 2-methoxyethyl methacrylate
    "CS": "chitosan",                        # text; PubChem: cesium
    "CO": "carbon monoxide",                 # context: "CO asphyxiant gas"; PubChem: cobalt
    "DES": "deep eutectic solvent",          # text; PubChem: diethylstilbestrol
    "BOB": "bis(oxalato)borate",             # context: "the BOB anion"; PubChem: a phenethylamine
    "LCO": "Lithium cobalt oxide",           # context: cathode; manual-mapping name; PubChem: chloric acid
    "LMO": "Lithium manganese oxide",        # context: spinel cathode; manual-mapping name
    "DMA": "N,N-dimethylacetamide",          # text; PubChem: a benzimidazole drug
    "DMPP": "dimethyl phenylphosphonite",    # text; PubChem: a piperazinium salt
    "BDM": "bisphenol A ethoxylate dimethacrylate",  # text; PubChem: diacetyl monoxime
    "GLN": "glutaronitrile",                 # context: listed with SCN and ADN as nitrile plasticizers; PubChem: glutamine
    "TMSP": "tris(trimethylsilyl) phosphite",  # text; PubChem: 3-trimethylsilylpropionic acid
    "BS": "1,4-butane sultone",              # text; PubChem: butyl stearate
    "BMP": "bis(2,2,2-trifluoroethyl) methyl phosphate",  # text; PubChem: a pyrimidinone
    "DIH": "1,6-diisocyanatohexane",         # text: di-isocyanato hexane (DIH); PubChem: diiodohydantoin
    "DMAP": "2,2-dimethoxy-2-phenylacetophenone",  # text: the paper's photoinitiator; PubChem: 4-dimethylaminopyridine
    "SSA": "sodium 4-vinylbenzenesulfonate", # text; PubChem: a nucleoside
    "GFC": "glass fiber cloth",              # text; PubChem: a nucleotide
    "PBI": "polybenzimidazole",              # text; PubChem: a perylene dye
    "SBR": "styrene-butadiene rubber",       # text; PubChem: a benzamide
    "RGO": "reduced graphene oxide",         # context; PubChem: a pyrroloindolone
    "PU": "polyurethane",                    # context; PubChem: plutonium
    "AC": "activated carbon",                # context: high-surface-area AC electrode; PubChem: actinium
    "CD": "cyclodextrin",                    # context: polyrotaxane; PubChem: cadmium
    "PEM": "polymer electrolyte membrane",   # context; PubChem: a fibrate drug
    "CEI": "cathode electrolyte interphase", # text; PubChem: a pyrazine
    "LIB": "lithium-ion battery",            # context; PubChem: a pyrimidine drug
    "LMB": "lithium metal battery",          # context; PubChem: a macrolide
    "EG": "ethylene glycol",                 # context: solvothermal solvent; PubChem: a glutamine derivative
    # Formulas whose PubChem hit is the wrong compound
    "LiSO3CF3": "Lithium trifluoromethanesulfonate",  # LiOTf; PubChem: a sulfinate isomer
    "Co3O4": "cobalt(II,III) oxide",         # PubChem: cobalt tetrahydrate
}

# Abbreviations whose PubChem hit was checked against the source text and
# is correct; these keep using the lookup (the cached result).
PUBCHEM_VERIFIED_ABBREVIATIONS = {
    "TEGDME", "DEGDME", "KFSI", "KTFSI", "AIBN", "TMPTMA", "EGDMA", "TEP",
    "GBL", "TEGDMA", "TMPTA", "TGIC", "TTF", "HDDA", "FEMC", "DEG", "TDI",
    "PMDETA", "PETMP", "PETA", "BPO", "DODT", "DMAC", "DMAc", "LiBETI",
    "LiTF", "BMIMBF4", "PP13TFSI", "PP13-TFSI", "PYR14FSI", "Py13-FSI",
    "EMI-FSI", "2-MeTHF", "MeCN", "DMSO-d6", "LPOS", "HCOOH",
}

# Generic words and phrases that are not one compound; PubChem resolved
# each to an unrelated molecule. Compared lower-case.
NON_CHEMICAL_TERMS = {
    "ambient temperature",   # -> DBCO-PEG4-alcohol (vendor synonym)
    "room temperature",
    "liquid", "solid", "low", "high",
    "salt",                  # -> sodium chloride
    "ester", "ether", "alcohol",   # a class, not one compound
    "graphite", "carbon black", "activated carbon",
    "graphene", "graphene oxide",  # -> methane
    "sulfonimide",           # -> folpet-like fungicide
    "resorcinol-formaldehyde",
    "hexamethylene diisocyanate trimer",  # -> the monomer
}
