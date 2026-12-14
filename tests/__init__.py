"""The test suite, as a package.

tests mirrors src/istari: a test lives in the directory of the package it
covers and is named after the module. Being a package is what lets two
packages have a test of the same name, and what puts the repository root on
sys.path so the shared fakes import as tests.support.
"""
