import { VoyageAIClient } from "voyageai";
import { EmbedRequestInputType } from "voyageai/api/types/EmbedRequestInputType.js";
import { Context } from "../../../types/index";
import { NomicEmbedding } from "../../nomic/helpers/embedding";
import { SuperVoyage } from "./voyage";

export class Embedding extends SuperVoyage {
  protected context: Context;
  private nomic: NomicEmbedding | null = null;

  constructor(client: VoyageAIClient, context: Context) {
    super(client, context);
    this.context = context;
    if (this.context.env.EMBEDDING_PROVIDER === "nomic") {
      this.nomic = new NomicEmbedding(context);
    }
  }

  async createEmbedding(text: string | null, inputType: EmbedRequestInputType = "document"): Promise<number[]> {
    if (text === null) {
      throw new Error("Text is null");
    } else {
      const embeddings = await this.createEmbeddings([text], inputType);
      return embeddings[0] ?? [];
    }
  }

  async createEmbeddings(texts: string[], inputType: EmbedRequestInputType = "document"): Promise<number[][]> {
    if (texts.length === 0) {
      return [];
    }
    if (this.nomic) {
      return this.nomic.createEmbeddings(texts, inputType);
    }
    const response = await this.client.embed({
      input: texts,
      model: "voyage-4-large",
      outputDimension: 1024,
      inputType,
    });
    if (!response.data) {
      return [];
    }
    return response.data.map((item) => item?.embedding ?? []);
  }
}
