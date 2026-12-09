#include "datagen.h"
#include "globals.h"
#include "misc.h"
#include "position.h"
#include "transposition_table.h"
#include "uci.h"

#include <cstring>

int main(int argc, char** argv) {
    init_all();

    // `thrawn datagen ...` generates training data and exits; see datagen.h.
    int status = 0;
    if (argc > 1 && std::strcmp(argv[1], "datagen") == 0)
        status = datagen_main(argc - 2, argv + 2);
    else
        uci_loop(pos);

    delete pos;
    delete tt;
    return status;
}
