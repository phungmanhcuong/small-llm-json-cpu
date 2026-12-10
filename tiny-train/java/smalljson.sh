#!/bin/sh
# Runs the tiny-model trainer with the settings Java is fastest with:
#   --add-modules jdk.incubator.vector   the JDK's vector API, for the fast matrix multiply (about 5x faster)
#   -XX:+UseParallelGC                   a garbage collector that handles the model's big tables well
# Build the jar first:  mvn -q -f tiny-train/java/pom.xml package
# Then, for example:    tiny-train/java/smalljson.sh new-model --size tiny --out base_tiny
# Extra settings for Java go in JAVA_OPTS, for example JAVA_OPTS=-Xmx4g.
exec java -XX:+UseParallelGC --add-modules jdk.incubator.vector $JAVA_OPTS \
    -jar "$(dirname "$0")/target/smalljson.jar" "$@"
