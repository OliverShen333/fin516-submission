"""model stage replacement adapter; launcher supplies the run roots and allocation."""
import sys
from pipeline import main
if __name__ == "__main__":
    main(["--stage", 'replacement', *sys.argv[1:]])
