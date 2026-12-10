/**
 * The training part of the Java version of small-llm-json-cpu (a pruned copy of java/), top-down. Start with the two pages: {@link smalljson.core.Model} (how a
 * language model computes) and {@link smalljson.core.Training} (how it learns). Then the parts they connect, one
 * class per idea (smalljson.parts), then the jobs and files around them (smalljson.support). Main runs the two jobs:
 * new-model and train.
 */
package smalljson;
