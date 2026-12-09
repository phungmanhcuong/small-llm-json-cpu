package smalljson.parts.kinds.dynconv;

import smalljson.parts.model.RotaryEmbedding;
import smalljson.parts.values.Angles;
import smalljson.parts.values.Positions;

/**
 * Stands in for the rotary step: works it out as before, and records the positions it was given. Every run of the
 * model gives the rotary step the position of each token (writing counts only real tokens, so padding is at
 * position 0). The convolutions use them to never reach back past the start of a text.
 */
public final class PositionTap extends RotaryEmbedding {
    private final TokenPlaces places;

    PositionTap(RotaryEmbedding rotary, int headDim, TokenPlaces places) {
        super(headDim, rotary.theta());
        this.places = places;
        train(rotary.isTraining());  // the same mode (training or testing) as the part it stands in for
    }

    @Override
    public Angles forward(Positions positions) {
        int rows = positions.rows();
        int width = positions.width();
        int[] flat = new int[rows * width];
        for (int r = 0; r < rows; r++) {
            for (int t = 0; t < width; t++) {
                flat[r * width + t] = positions.at(r, t);
            }
        }
        places.record(flat, rows, width);
        return super.forward(positions);
    }
}
