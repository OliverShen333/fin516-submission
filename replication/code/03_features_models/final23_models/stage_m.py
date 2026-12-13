"""model stage M adapter; launcher supplies the run roots and allocation."""
import sys
from pipeline import main
if __name__ == "__main__":
    main(["--stage", 'M', *sys.argv[1:]])
