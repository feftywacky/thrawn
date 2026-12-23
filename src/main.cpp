#include "datagen.h"
#include "globals.h"
#include "misc.h"
#include "nnue_tool.h"
#include "position.h"
#include "transposition_table.h"
#include "uci.h"

#include <cstring>

int main(int argc, char** argv) {
    init_all();

    // `thrawn datagen ...` generates training data and `thrawn nnue ...` runs
    // the network's developer tooling (see datagen.h, nnue_tool.h); both exit
    // when done. Anything else is the UCI loop.
    int status = 0;
    if (argc > 1 && std::strcmp(argv[1], "datagen") == 0)
        status = datagen_main(argc - 2, argv + 2);
    else if (argc > 1 && std::strcmp(argv[1], "nnue") == 0)
        status = nnue_tool_main(argc - 2, argv + 2);
    else
        uci_loop(pos);

    delete pos;
    delete tt;
    return status;
}
