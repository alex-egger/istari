"""One module per `istari bench` subcommand.

cli.py owns the parser and dispatches. Each command here owns one job, its
defaults, and the reasoning behind them - which is why they are separate
modules rather than seven functions in the file that also has to hold the
parser. No command imports another.
"""
