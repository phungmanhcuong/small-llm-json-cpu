#!/bin/sh
# Runs the Java version with the settings it is fastest with:
#   --add-modules jdk.incubator.vector   the JDK's vector API, for the fast matrix multiply (about 5x faster)
#   -XX:+UseParallelGC                   a garbage collector that handles the model's big tables well
# Build the jar first:  mvn -q -f java/pom.xml package -DskipTests
# Then, for example:    java/smalljson.sh make-data data
# Extra settings for Java go in JAVA_OPTS, for example JAVA_OPTS=-Xmx16g.
exec java -XX:+UseParallelGC --add-modules jdk.incubator.vector $JAVA_OPTS \
    -jar "$(dirname "$0")/target/smalljson.jar" "$@"
