"""model stage H13 adapter; launcher supplies the run roots and allocation."""
import sys
from pipeline import main
if __name__ == "__main__":
    main(["--stage", 'H13', *sys.argv[1:]])
