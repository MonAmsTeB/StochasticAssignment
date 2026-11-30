from dataclasses import replace
from config import BASE
from board import city
from exact import person_outcome, crowd_density
from simulate import run

board = city(BASE.N)
no_lines = replace(BASE, c=BASE.n)              # enough bartenders: nobody waits
print(person_outcome(board, no_lines))          # exact P(home), P(out), expected turns
print(run(board, BASE, R=10))                   # outputs of 10 simulated nights
print(run(board, replace(BASE, c=1), R=10))     # the same with one bartender per bar
