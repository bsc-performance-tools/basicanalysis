#!/usr/bin/env python3

"""Download the libraries of the exports of the interactive report.

Optional: the PNG, ZIP and assessment slides exports of the report use two
JavaScript libraries that BasicAnalysis does not distribute. Without them,
the browser loads them from internet. After running this script once, they
are written in the new reports, whose exports then work without internet.
"""

from __future__ import print_function

import argparse
import hashlib
import os
import sys

from urllib.request import urlopen


# Where the script saves the libraries and the report looks for them.
LIBRARIES_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "export_libraries")

# (file, address, SHA-256, licence). html2canvas: PNG images; JSZip: ZIP
# files and assessment slides.
EXPORT_LIBRARIES = (
    ("html2canvas-1.4.1.min.js",
     "https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js",
     "e87e550794322e574a1fda0c1549a3c70dae5a93d9113417a429016838eab8cb", "MIT"),
    ("jszip-3.10.1.min.js",
     "https://cdn.jsdelivr.net/npm/jszip@3.10.1/dist/jszip.min.js",
     "acc7e41455a80765b5fd9c7ee1b8078a6d160bbbca455aeae854de65c947d59e", "MIT or GPLv3"),
)


def is_correct(content, checksum):
    """Whether the content is that of the official file."""
    return hashlib.sha256(content).hexdigest() == checksum


def read_library(name, checksum):
    """Code of a library of LIBRARIES_DIR, or None when it is not there. A
    file that is not the official one is not used."""
    path = os.path.join(LIBRARIES_DIR, name)
    try:
        with open(path, "rb") as handle:
            content = handle.read()
    except OSError:
        return None
    if not is_correct(content, checksum):
        print("==Warning== {} is not the expected file and is not used. Run "
              "get_export_libraries.py again.".format(path))
        return None
    return content.decode("utf-8")


def download_libraries():
    """Save the libraries in LIBRARIES_DIR; whether all of them are there."""
    complete = True
    for name, address, checksum, licence in EXPORT_LIBRARIES:
        path = os.path.join(LIBRARIES_DIR, name)
        try:
            with open(path, "rb") as handle:
                if is_correct(handle.read(), checksum):
                    print("{} ({}): already there".format(name, licence))
                    continue
        except OSError:
            pass
        try:
            with urlopen(address, timeout=60) as response:
                content = response.read()
            if not is_correct(content, checksum):
                raise ValueError("the checksum is not the expected one")
            os.makedirs(LIBRARIES_DIR, exist_ok=True)
            with open(path, "wb") as handle:
                handle.write(content)
            print("{} ({}): saved".format(name, licence))
        except (OSError, ValueError) as error:
            complete = False
            print("==ERROR== {}: {}".format(name, error))
            print("          Download it on another computer from\n"
                  "          {}\n          and save it as\n          {}".format(
                      address, path))
    return complete


def main():
    argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    if not download_libraries():
        sys.exit(1)
    print("The exports of the new reports work without internet.")


if __name__ == "__main__":
    main()
