# Select the requested site modules and keep the caller's interpreter when using no module.
fin516_load_modules() {
    local requested=${FIN516_PYTHON_MODULE-}
    local extra=${FIN516_EXTRA_MODULES-}
    local init loaded
    if [[ -z "$requested" && -z "$extra" ]]; then
        return 0
    fi
    if ! type module >/dev/null 2>&1; then
        for init in "${MODULESHOME:-/usr/share/Modules}/init/bash" /etc/profile.d/modules.sh /etc/profile.d/lmod.sh; do
            if [[ -r "$init" ]]; then
                source "$init"
                type module >/dev/null 2>&1 && break
            fi
        done
    fi
    if ! type module >/dev/null 2>&1; then
        echo 'Initialize the site module system or clear FIN516_PYTHON_MODULE and FIN516_EXTRA_MODULES.' >&2
        return 2
    fi
    if [[ -n "$requested" ]]; then
        module purge || return
        if ! module load "$requested"; then
            echo "Cannot load FIN516_PYTHON_MODULE=$requested. Set it to an available module or clear it." >&2
            return 2
        fi
    fi
    local -a modules
    read -r -a modules <<< "$extra"
    for loaded in "${modules[@]}"; do
        module load "$loaded" || return
    done
    export FIN516_PYTHON_MODULE="$requested"
}
