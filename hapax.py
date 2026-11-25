#!/usr/bin/env python3
"""Convenience launcher: python hapax.py <url|file> [...] -o dataset.csv"""
import sys

from hapaxlegomenon.cli import main

if __name__ == "__main__":
    sys.exit(main())
