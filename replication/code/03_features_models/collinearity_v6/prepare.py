"""Import shipped collinearity helpers without writing into the checkout."""
from diagnostics import diagnose
from signal_wf_v6 import build, layer_groups

def main():
    assert all(callable(function) for function in [diagnose, build, layer_groups])
    print('Shipped collinearity helpers imported successfully')

if __name__ == '__main__':
    main()
