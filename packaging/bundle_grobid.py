"""Build the GROBID archive the `glisk` command downloads (zotero_rag/app/launcher.py).

GROBID publishes no build to run outside Docker. This takes one made from its
sources and keeps what full-text parsing with the CRF models opens, for macOS and
Linux. The result is attached to the release grobid-0.9.0, its sha256 is in the
launcher. Needs a Mac with the Xcode command line tools and a JDK 21:

    git clone --depth 1 --branch 0.9.0 https://github.com/kermitt2/grobid.git
    (cd grobid && ./gradlew :grobid-service:distZip)
    python packaging/bundle_grobid.py grobid build
"""

import hashlib
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2], "grobid-0.9.0")
shutil.rmtree(out, ignore_errors=True)
out.mkdir(parents=True)
[dist] = (src / "grobid-service/build/distributions").glob("*.zip")
with zipfile.ZipFile(dist) as z:
    for info in z.infolist():
        if info.filename.endswith(".jar") and "lingua-" not in info.filename:
            target = out / "lib" / Path(info.filename).name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(z.read(info))

home = src / "grobid-home"


def skip(folder, names):
    rel = Path(folder).relative_to(home).as_posix()
    drop = {n for n in names if n.startswith("win-") or n == "lin-32"}
    if rel == ".":
        drop |= {"pdf2xml", "scripts", "build", "build.gradle", "tmp"} & set(names)
    if rel == "models":
        drop |= {n for n in names if "BidLSTM" in n or n.endswith("_gru") or n == "patent"}
    elif rel.startswith("models/"):
        drop |= {"article", "sdo"} & set(names)
    return drop


shutil.copytree(home, out / "grobid-home", ignore=skip)
shutil.copy2(src / "LICENSE", out / "LICENSE")

# On a Mac, pdfalto loads fontconfig from Homebrew, which few people have. It only looks up the
# installed fonts with it, so a stand-in that knows of none goes next to it: same output on 225 PDFs.
STAND_IN = """
void *FcInitLoadConfigAndFonts(void) { return 0; }
void *FcPatternBuild(void *pattern, ...) { return 0; }
void *FcObjectSetBuild(const char *first, ...) { return 0; }
void *FcFontList(void *config, void *pattern, void *objects) {
    static struct { int nfont, sfont; void **fonts; } none;
    return &none;
}
int FcPatternGetString(void) { return 1; }
int FcPatternGetInteger(void) { return 1; }
void FcConfigDestroy(void *config) {}
void FcFontSetDestroy(void *set) {}
void FcObjectSetDestroy(void *set) {}
void FcPatternDestroy(void *pattern) {}
"""
LIBRARY = "libfontconfig.1.dylib"
for folder, arch, prefix in (("mac_arm-64", "arm64", "/opt/homebrew"), ("mac-64", "x86_64", "/usr/local")):
    pdfalto = out / "grobid-home/pdfalto" / folder / "pdfalto"
    stand_in = pdfalto.with_name(LIBRARY)
    subprocess.run(["clang", "-dynamiclib", "-arch", arch, "-mmacosx-version-min=15.0", "-compatibility_version", "17",
                    "-install_name", f"@loader_path/{LIBRARY}", "-x", "c", "-", "-o", stand_in],
                   input=STAND_IN, text=True, check=True)
    subprocess.run(["install_name_tool", "-change", f"{prefix}/opt/fontconfig/lib/{LIBRARY}",
                    f"@loader_path/{LIBRARY}", pdfalto], check=True)
    subprocess.run(["codesign", "--force", "--sign", "-", pdfalto, stand_in], check=True)
    assert "/opt/" not in subprocess.run(["otool", "-L", pdfalto], capture_output=True, text=True, check=True).stdout

# The jars in the order GROBID's own start script lists them: "lib/*" has none, and some overlap.
with zipfile.ZipFile(dist) as z:
    [script] = [n for n in z.namelist() if n.endswith("/bin/grobid-service")]
    jars = re.search(r"^CLASSPATH=(.*)$", z.read(script).decode(), re.MULTILINE)[1].replace("$APP_HOME/", "").split(":")
jars = [j for j in dict.fromkeys(jars) if (out / j).exists()]
assert len(jars) == len(list((out / "lib").iterdir()))
opens = [f"--add-opens=java.base/{p}=ALL-UNNAMED" for p in ("java.lang", "sun.nio.ch", "java.io")]
# English whatever the system: elsewhere GROBID writes coordinates as "87,01", and commas separate them.
(out / "grobid.args").write_text("\n".join([
    *opens, "-Duser.language=en", "-Duser.country=US", "-Xmx4g",
    "-cp", ":".join(jars), "org.grobid.service.main.GrobidServiceApplication"]) + "\n")

# Reachable from this computer only, and each model loaded when first used.
config = out / "grobid-home/config/grobid.yaml"
text = config.read_text()
for port in ("8070", "8071"):
    assert text.count(f"port: {port}\n") == 1
    text = text.replace(f"port: {port}\n", f"port: {port}\n      bindHost: 127.0.0.1\n")
assert "modelPreload: true" in text
config.write_text(text.replace("modelPreload: true", "modelPreload: false"))

archive = out.with_name(f"{out.name}-crf-2.tar.xz")
with tarfile.open(archive, "w:xz") as tar:
    tar.add(out, out.name, filter=lambda info: info.replace(uid=0, gid=0, uname="", gname="", deep=False))
with archive.open("rb") as file:
    print(archive, hashlib.file_digest(file, "sha256").hexdigest())
