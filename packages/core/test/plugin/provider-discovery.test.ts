import { AI } from "@opencode/ai/effect"
import { Bus } from "@opencode/core/bus"
import { Config } from "@opencode/core/config"
import { ConfigIdentityPlugin } from "@opencode/core/config/plugin/identity"
import { ConfigProviderPlugin } from "@opencode/core/config/plugin/provider"
import { Credential } from "@opencode/core/credential"
import { AIHttpClient } from "@opencode/core/effect/app-node-platform"
import { Identity } from "@opencode/core/identity"
import { Integration } from "@opencode/core/integration"
import { Model } from "@opencode/core/model"
import { Plugin } from "@opencode/core/plugin"
import { PluginHost } from "@opencode/core/plugin/host"
import { GatewayDiscoveryPlugin } from "@opencode/core/plugin/provider/discovery"
import { Provider } from "@opencode/core/provider"
import { Document, Event, Info } from "@opencode/schema/config"
import { Money } from "@opencode/schema/money"
import { describe, expect } from "bun:test"
import { Effect, Schema } from "effect"
import { HttpClient, HttpClientResponse } from "effect/http"
import { TestClock } from "effect/testing"
import { advance, drain } from "../lib/clock"
import { eventually } from "../lib/eventually"
import { testEffect } from "../lib/effect"
import { PluginTestLayer } from "./fixture"

const it = testEffect(PluginTestLayer)
const providerID = Provider.ID.make("acme-ai")
const decode = Schema.decodeUnknownSync(Info)
const price = (value: number) => Money.USDPerMillionTokens.make(value)

type Reply = { readonly status: number; readonly body: unknown }

// An in-house gateway. `replies` answers a path; the OpenAI-style list pages two models at a time.
const gateway = Effect.acquireRelease(
  Effect.sync(() => {
    const state = {
      list: [
        { id: "openai/gpt-6-astra", object: "model", owned_by: "openai" },
        { id: "claude-sonnet-5-5", object: "model", owned_by: "anthropic" },
        { id: "acme-coder", object: "model", owned_by: "acme" },
        { id: "text-embedding-3-small", object: "model", owned_by: "openai" },
      ] as unknown[],
      replies: new Map<string, Reply | Promise<Reply>>(),
      requests: [] as { readonly url: URL; readonly headers: Headers }[],
    }
    const server = Bun.serve({
      port: 0,
      fetch: async (request) => {
        const url = new URL(request.url)
        state.requests.push({ url, headers: request.headers })
        const reply = await state.replies.get(url.pathname)
        if (reply) return Response.json(reply.body, { status: reply.status })
        if (url.pathname !== "/v1/models") return new Response(null, { status: 404 })
        const after = url.searchParams.get("after")
        const start = after ? state.list.findIndex((item) => (item as { id?: string }).id === after) + 1 : 0
        const data = state.list.slice(start, start + 2)
        const last = data.at(-1) as { id?: string } | undefined
        return Response.json({ object: "list", data, has_more: start + 2 < state.list.length, last_id: last?.id })
      },
    })
    return { state, origin: server.url.origin, server }
  }),
  ({ server }) => Effect.promise(() => server.stop(true)),
)

// A slice of models.dev.
const catalog = Effect.fn(function* () {
  const host = yield* PluginHost.make(yield* Plugin.Service, "test")
  const model = (provider: string, id: string, patch: Partial<Model.Info>): Model.Info => ({
    ...Model.Info.default(Provider.ID.make(provider), Model.ID.make(id)),
    ...patch,
  })
  yield* host.provider.transform((editor) => {
    editor.add({
      info: { ...Provider.Info.empty(Provider.ID.make("openai")), package: "@opencode/ai/providers/openai" },
      models: [
        model("openai", "gpt-6-astra", {
          name: "GPT-6 Astra",
          family: Model.Family.make("gpt"),
          capabilities: { tools: true, input: ["text", "image", "pdf"], output: ["text"] },
          limit: { context: 1_050_000, input: 922_000, output: 128_000 },
          cost: [{ input: price(5), output: price(30), cache: { read: price(0.5), write: price(0) } }],
          variants: [{ id: Model.VariantID.make("low") }, { id: Model.VariantID.make("high") }],
        }),
        model("openai", "text-embedding-3-small", { name: "Embedding", type: "embedding" }),
      ],
    })
    editor.add({
      info: { ...Provider.Info.empty(Provider.ID.make("deepseek")), package: "@opencode/ai/providers/deepseek" },
      models: [
        model("deepseek", "deepseek-v4-pro", {
          variants: ["none", "low", "high", "max"].map((id) => ({ id: Model.VariantID.make(id) })),
        }),
      ],
    })
    editor.add({
      info: { ...Provider.Info.empty(Provider.ID.make("anthropic")), package: "@opencode/ai/providers/anthropic" },
      models: [
        model("anthropic", "claude-sonnet-5-5", {
          name: "Claude Sonnet 5.5",
          capabilities: { tools: true, input: ["text", "image", "pdf"], output: ["text"] },
          limit: { context: 1_000_000, output: 128_000 },
        }),
      ],
    })
  })
})

const acme = (origin: string, patch: Record<string, unknown> = {}) => ({
  name: "Acme AI",
  package: "@opencode/ai/providers/openai-compatible",
  settings: { baseURL: `${origin}/v1` },
  discovery: { format: "openai", path: "/v1/models" },
  ...patch,
})

const configure = Effect.fn(function* (info: Record<string, unknown>) {
  const config = yield* Config.Test
  yield* config.setEntries([new Document({ type: "document", info: decode(info) })])
})

const reconfigure = Effect.fn(function* (info: Record<string, unknown>) {
  const bus = yield* Bus.Service
  yield* configure(info)
  yield* bus.publish(Event.Updated, {})
})

// Config's plugin first, as in production, so the provider and its settings exist when discovery starts.
const install = Effect.fn(function* () {
  const plugin = yield* Plugin.Service
  yield* ConfigProviderPlugin.Plugin.effect(yield* PluginHost.make(plugin, "test"))
  yield* GatewayDiscoveryPlugin.effect(yield* PluginHost.make(plugin, "test"))
})

const modelIDs = Effect.gen(function* () {
  const models = yield* Model.Service
  return (yield* models.all())
    .filter((model) => model.providerID === providerID)
    .map((model): string => model.id)
    .toSorted()
})

const discovered = (id: string) =>
  Effect.gen(function* () {
    const models = yield* Model.Service
    return yield* eventually(models.get(providerID, Model.ID.make(id)), (model) => model !== undefined)
  })

// A command identity whose token stands in for the company's sign-in.
const commandIdentity = {
  type: "command",
  name: "Acme SSO",
  command: [process.execPath, "-e", "process.stdout.write('acme-jwt')"],
}

describe("GatewayDiscoveryPlugin", () => {
  it.effect("uses the provider's client certificate and refreshes with the default client when it is removed", () =>
    Effect.gen(function* () {
      const origin = "https://gateway.test"
      const tls = { cert: "test-cert", key: "test-key", passphrase: "test-passphrase" }
      const certificates: Provider.Settings["tls"][] = []
      const client = (id: string) =>
        HttpClient.make((request) =>
          Effect.gen(function* () {
            certificates.push(yield* AI.CurrentTls)
            return HttpClientResponse.fromWeb(request, Response.json({ data: [{ id }] }))
          }),
        )
      yield* configure({
        providers: { "acme-ai": acme(origin, { settings: { baseURL: `${origin}/v1`, tls } }) },
      })
      yield* install().pipe(
        Effect.provideService(HttpClient.HttpClient, client("public")),
        Effect.provideService(AIHttpClient, client("company")),
      )

      expect(yield* eventually(modelIDs, (ids) => ids.length > 0)).toEqual(["company"])
      expect(certificates).toEqual([tls])

      yield* reconfigure({ providers: { "acme-ai": acme(origin) } })
      expect(yield* eventually(modelIDs, (ids) => ids.includes("public"))).toEqual(["public"])
      expect(certificates).toEqual([tls, undefined])
    }),
  )

  it.live("lists an in-house gateway's models with the identity's token and models.dev's metadata", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      yield* configure({
        identities: { acme: commandIdentity },
        providers: {
          "acme-ai": acme(acmeGateway.origin, {
            identity: "acme",
            models: { "acme-coder": { name: "Acme Coder", limit: { context: 131_072, output: 16_384 } } },
          }),
        },
      })
      yield* catalog()
      yield* install()

      yield* eventually(modelIDs, (ids) => ids.length === 3)
      expect(acmeGateway.state.requests.map((request) => `${request.url.pathname}${request.url.search}`)).toEqual([
        "/v1/models",
        "/v1/models?after=claude-sonnet-5-5",
      ])
      expect(acmeGateway.state.requests[0]?.headers.get("authorization")).toBe("Bearer acme-jwt")
      // The embedding model isn't offered: models.dev says it isn't a chat model.
      expect(yield* modelIDs).toEqual(["acme-coder", "claude-sonnet-5-5", "openai/gpt-6-astra"])
      expect(yield* discovered("openai/gpt-6-astra")).toMatchObject({
        modelID: "openai/gpt-6-astra",
        name: "GPT-6 Astra",
        family: "gpt",
        // An OpenAI-compatible gateway carries text and images; PDFs only when it says so.
        capabilities: { tools: true, input: ["text", "image"], output: ["text"] },
        limit: { context: 1_050_000, input: 922_000, output: 128_000 },
        // models.dev's price is the maker's, not necessarily the gateway's.
        cost: [],
      })
      expect((yield* discovered("openai/gpt-6-astra"))?.variants.map((variant): string => variant.id)).toEqual([
        "low",
        "high",
      ])
      expect(yield* discovered("claude-sonnet-5-5")).toMatchObject({
        name: "Claude Sonnet 5.5",
        limit: { context: 1_000_000, output: 128_000 },
      })
      // Nobody describes it but config, so tools stay on and only text goes in.
      expect(yield* discovered("acme-coder")).toMatchObject({
        name: "Acme Coder",
        capabilities: { tools: true, input: ["text"], output: ["text"] },
        limit: { context: 131_072, output: 16_384 },
      })
    }),
  )

  it.live("fills an identity's token into a header that names it instead of the bearer token", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      yield* configure({
        identities: { acme: commandIdentity },
        providers: {
          "acme-ai": acme(acmeGateway.origin, { identity: "acme", headers: { "x-acme-token": "{identity:acme}" } }),
        },
      })
      yield* install()

      yield* discovered("acme-coder")
      expect(acmeGateway.state.requests[0]?.headers.get("x-acme-token")).toBe("acme-jwt")
      expect(acmeGateway.state.requests[0]?.headers.has("authorization")).toBe(false)
    }),
  )

  it.live("keeps configured models on sign-out and discovers the next account's models on sign-in", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      const credentials = yield* Credential.Service
      const integrations = yield* Integration.Service
      const identity = { issuer: "https://sso.acme.test", client_id: "opencode" }
      yield* configure({
        identities: { acme: { type: "oidc", name: "Acme SSO", ...identity } },
        providers: {
          "acme-ai": acme(acmeGateway.origin, { identity: "acme", models: { "team-model": { name: "Team model" } } }),
        },
      })
      const signIn = (access: string) =>
        credentials.create({
          integrationID: Identity.integrationID("acme"),
          value: Credential.OAuth.make({
            type: "oauth",
            methodID: Identity.METHOD,
            access,
            refresh: "acme-refresh",
            expires: 0,
            metadata: identity,
          }),
        })
      const stored = yield* signIn("acme-jwt")
      const plugin = yield* Plugin.Service
      yield* ConfigIdentityPlugin.Plugin.effect(yield* PluginHost.make(plugin, "test"))
      yield* install()

      yield* discovered("openai/gpt-6-astra")
      expect(acmeGateway.state.requests.at(-1)?.headers.get("authorization")).toBe("Bearer acme-jwt")

      yield* integrations.connection.remove(stored.id)
      expect(yield* eventually(modelIDs, (ids) => ids.length === 1)).toEqual(["team-model"])

      acmeGateway.state.list = [{ id: "new-model" }]
      yield* signIn("new-jwt")
      expect(yield* eventually(modelIDs, (ids) => ids.length > 1)).toEqual(["new-model", "team-model"])
      expect(acmeGateway.state.requests.at(-1)?.headers.get("authorization")).toBe("Bearer new-jwt")
    }),
  )

  it.effect("authenticates with a saved key and the provider's headers, at the configured path", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      const credentials = yield* Credential.Service
      acmeGateway.state.replies.set("/internal/catalog", {
        status: 200,
        body: { data: [{ id: "acme-coder" }, { id: "acme-coder" }, { id: "" }, { object: "model" }] },
      })
      yield* configure({
        providers: {
          "acme-ai": acme(acmeGateway.origin, {
            settings: { baseURL: `${acmeGateway.origin}/v1`, apiKey: "sk-config" },
            headers: { "x-acme-team": "platform" },
            discovery: { format: "openai", path: "/internal/catalog?team=platform" },
          }),
        },
      })
      yield* credentials.create({
        integrationID: Integration.ID.make("acme-ai"),
        value: Credential.Key.make({ type: "key", key: "sk-saved" }),
      })
      yield* install()

      yield* discovered("acme-coder")
      const request = acmeGateway.state.requests[0]
      expect(`${request?.url.pathname}${request?.url.search}`).toBe("/internal/catalog?team=platform")
      expect(request?.headers.get("authorization")).toBe("Bearer sk-saved")
      expect(request?.headers.get("x-acme-team")).toBe("platform")
      expect(yield* modelIDs).toEqual(["acme-coder"])
    }),
  )

  it.effect("never sends the credential to another host, whatever the path says", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      const other = yield* gateway
      const config = yield* Config.Test
      const host = new URL(other.origin).host
      // URL parsing reads a backslash as a slash and drops tabs, so each of these names the other host.
      const paths = [`//${host}/v1/models`, `/\\${host}/v1/models`, `/\t/${host}/v1/models`]
      for (const path of paths) {
        expect(new URL(path, acmeGateway.origin).origin).toBe(other.origin)
        expect(() => decode({ providers: { "acme-ai": { discovery: { format: "openai", path } } } })).toThrow()
      }
      // A config that skipped the schema still sends nothing there.
      const info = decode({
        providers: {
          "acme-ai": acme(acmeGateway.origin, { settings: { baseURL: acmeGateway.origin, apiKey: "sk-secret" } }),
        },
      })
      const provider = info.providers?.["acme-ai"]
      yield* config.setEntries([
        new Document(
          {
            type: "document",
            info: {
              ...info,
              providers: { "acme-ai": { ...provider, discovery: { format: "openai", path: paths[1] } } },
            },
          },
          { disableChecks: true },
        ),
      ])
      yield* install()
      yield* drain

      expect(other.state.requests).toEqual([])
      expect(acmeGateway.state.requests).toEqual([])
    }),
  )

  it.effect("reads limits, modalities, tool support and prices from an OpenRouter-shaped list", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      acmeGateway.state.replies.set("/v1/models", {
        status: 200,
        body: {
          data: [
            {
              id: "acme/vision-coder",
              context_length: 200_000,
              max_output_tokens: 32_000,
              architecture: { input_modalities: ["text", "image", "file"], output_modalities: ["text"] },
              supported_parameters: ["tools", "reasoning"],
              reasoning: { supported_efforts: null },
              pricing: { prompt: "0.000002", completion: "0.000008", input_cache_read: "0.0000005" },
            },
            { id: "acme/plain", supported_parameters: ["temperature"] },
            { id: "openai/gpt-6-astra", reasoning: { supported_efforts: ["xhigh"] } },
            { id: "acme/painter", architecture: { output_modalities: ["image"] } },
          ],
        },
      })
      yield* configure({ providers: { "acme-ai": acme(acmeGateway.origin, { discovery: { format: "openrouter" } }) } })
      yield* catalog()
      yield* install()

      expect(yield* discovered("acme/vision-coder")).toMatchObject({
        capabilities: { tools: true, input: ["text", "image", "pdf"], output: ["text"] },
        limit: { context: 200_000, output: 32_000 },
        cost: [{ input: 2, output: 8, cache: { read: 0.5, write: 2 } }],
      })
      expect((yield* discovered("acme/vision-coder"))?.variants.length).toBeGreaterThan(0)
      expect(yield* discovered("acme/plain")).toMatchObject({ capabilities: { tools: false, input: ["text"] } })
      expect((yield* discovered("openai/gpt-6-astra"))?.variants).toEqual([
        { id: Model.VariantID.make("xhigh"), settings: { reasoningEffort: "xhigh" } },
      ])
      expect(yield* modelIDs).toEqual(["acme/plain", "acme/vision-coder", "openai/gpt-6-astra"])
    }),
  )

  it.effect("uses OpenRouter's supported efforts ahead of the maker's variants, behind explicit config", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      const id = "deepseek/deepseek-v4-pro"
      acmeGateway.state.list = [
        {
          id,
          supported_parameters: ["tools", "reasoning"],
          reasoning: { supported_efforts: ["none", "high", "xhigh"] },
        },
        { id: "pinned", reasoning: { supported_efforts: ["high"] } },
      ]
      yield* configure({
        providers: {
          "acme-ai": acme(acmeGateway.origin, {
            package: "@opencode/ai/providers/openrouter",
            discovery: { format: "openrouter" },
            models: { pinned: { capabilities: { reasoning: { supported: true, effort: ["low"] } } } },
          }),
        },
      })
      yield* catalog()
      yield* install()

      expect((yield* discovered(id))?.variants).toEqual([
        { id: Model.VariantID.make("none"), settings: { reasoning: { effort: "none" } } },
        { id: Model.VariantID.make("high"), settings: { reasoning: { effort: "high" } } },
        { id: Model.VariantID.make("xhigh"), settings: { reasoning: { effort: "xhigh" } } },
      ])
      expect((yield* discovered("pinned"))?.variants).toEqual([
        { id: Model.VariantID.make("low"), settings: { reasoning: { effort: "low" } } },
      ])
    }),
  )

  it.effect("reads LiteLLM's model info, and its plain list when the key can't read model info", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      const info = (name: string, model_info: Record<string, unknown>) => ({ model_name: name, model_info })
      acmeGateway.state.replies.set("/v1/model/info", {
        status: 200,
        body: {
          data: [
            info("coder", {
              mode: "chat",
              max_input_tokens: 200_000,
              max_output_tokens: 64_000,
              supports_function_calling: true,
              supports_vision: true,
              input_cost_per_token: 0.000003,
              output_cost_per_token: 0.000015,
            }),
            // A second deployment of the same name, with a smaller window and no vision.
            info("coder", {
              mode: "chat",
              max_input_tokens: 128_000,
              supports_function_calling: true,
              supports_vision: false,
            }),
            info("openai/gpt-6-astra", { mode: "chat", supports_reasoning: true }),
            info("openai/gpt-6-astra", { mode: "chat", supports_reasoning: false }),
            info("embedder", { mode: "embedding" }),
          ],
        },
      })
      yield* configure({ providers: { "acme-ai": acme(acmeGateway.origin, { discovery: { format: "litellm" } }) } })
      yield* catalog()
      yield* install()

      expect(yield* discovered("coder")).toMatchObject({
        capabilities: { tools: true, input: ["text"] },
        limit: { context: 128_000, output: 64_000 },
        cost: [{ input: 3, output: 15, cache: { read: 3, write: 3 } }],
      })
      expect((yield* discovered("openai/gpt-6-astra"))?.variants).toEqual([])
      expect(yield* modelIDs).toEqual(["coder", "openai/gpt-6-astra"])

      acmeGateway.state.replies.set("/v1/model/info", { status: 404, body: {} })
      acmeGateway.state.replies.set("/v1/models", { status: 200, body: { data: [{ id: "coder" }, { id: "other" }] } })
      yield* reconfigure({
        providers: {
          "acme-ai": acme(acmeGateway.origin, {
            discovery: { format: "litellm" },
            headers: { "x-key-scope": "inference" },
          }),
        },
      })
      expect(yield* eventually(modelIDs, (ids) => ids.includes("other"))).toEqual(["coder", "other"])
    }),
  )

  it.effect("reads LiteLLM's model group info when the key can't read model info", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      acmeGateway.state.replies.set("/v1/model/info", { status: 404, body: {} })
      acmeGateway.state.replies.set("/model_group/info", {
        status: 200,
        body: {
          data: [
            {
              model_group: "glm",
              providers: ["openai"],
              mode: "chat",
              max_input_tokens: 200_000,
              max_output_tokens: 64_000,
              input_cost_per_token: 0.000001,
              output_cost_per_token: 0.000004,
              supports_vision: true,
              supports_function_calling: true,
              supports_reasoning: true,
              supported_reasoning_efforts: ["low", "high", "max"],
            },
            { model_group: "embedder", providers: ["openai"], mode: "embedding" },
          ],
        },
      })
      yield* configure({ providers: { "acme-ai": acme(acmeGateway.origin, { discovery: { format: "litellm" } }) } })
      yield* catalog()
      yield* install()

      const glm = yield* discovered("glm")
      expect(glm).toMatchObject({
        capabilities: { tools: true, input: ["text", "image"], output: ["text"] },
        limit: { context: 200_000, output: 64_000 },
        // The model group info has no cache prices, so cached tokens are priced as input.
        cost: [{ input: 1, output: 4, cache: { read: 1, write: 1 } }],
      })
      expect(glm?.variants).toEqual(
        ["low", "high", "max"].map((effort) => ({
          id: Model.VariantID.make(effort),
          settings: { reasoningEffort: effort },
        })),
      )
      expect(yield* modelIDs).toEqual(["glm"])
      expect(acmeGateway.state.requests.map((request) => request.url.pathname)).toEqual([
        "/v1/model/info",
        "/model_group/info",
      ])
    }),
  )

  it.effect("takes only true as a LiteLLM model group's word on what the model supports", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      // A model group answers false, and no efforts, both for what no deployment supports and for what nobody set.
      const group = (id: string, efforts: readonly string[] | null) => ({
        model_group: id,
        providers: ["openai"],
        mode: "chat",
        max_input_tokens: null,
        max_output_tokens: null,
        input_cost_per_token: null,
        output_cost_per_token: null,
        supports_vision: false,
        supports_function_calling: false,
        supports_reasoning: false,
        supported_reasoning_efforts: efforts,
      })
      acmeGateway.state.replies.set("/v1/model/info", { status: 403, body: { error: { message: "not allowed" } } })
      acmeGateway.state.replies.set("/model_group/info", {
        status: 200,
        body: { data: [group("chat", null), group("openai/gpt-6-astra", null), group("deepseek/deepseek-v4-pro", [])] },
      })
      yield* configure({ providers: { "acme-ai": acme(acmeGateway.origin, { discovery: { format: "litellm" } }) } })
      yield* catalog()
      yield* install()

      // Nobody describes it, so tools stay on and only text goes in.
      expect(yield* discovered("chat")).toMatchObject({
        capabilities: { tools: true, input: ["text"], output: ["text"] },
        variants: [],
        cost: [],
      })
      // models.dev describes it, and false doesn't overrule that.
      const astra = yield* discovered("openai/gpt-6-astra")
      expect(astra).toMatchObject({
        capabilities: { tools: true, input: ["text", "image"], output: ["text"] },
        limit: { context: 1_050_000, input: 922_000, output: 128_000 },
      })
      expect(astra?.variants.map((variant): string => variant.id)).toEqual(["low", "high"])
      expect((yield* discovered("deepseek/deepseek-v4-pro"))?.variants.map((variant): string => variant.id)).toEqual([
        "none",
        "low",
        "high",
        "max",
      ])
    }),
  )

  it.effect("reads LiteLLM's plain list when the key can read neither model info nor model group info", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      const litellm = (scope: string) => ({
        providers: {
          "acme-ai": acme(acmeGateway.origin, { discovery: { format: "litellm" }, headers: { "x-key-scope": scope } }),
        },
      })
      acmeGateway.state.replies.set("/v1/model/info", { status: 403, body: { error: { message: "not allowed" } } })
      acmeGateway.state.replies.set("/model_group/info", { status: 404, body: {} })
      acmeGateway.state.replies.set("/v1/models", {
        status: 200,
        body: { data: [{ id: "glm", max_input_tokens: 128_000 }] },
      })
      yield* configure(litellm("inference"))
      yield* install()

      expect(yield* discovered("glm")).toMatchObject({
        capabilities: { tools: true, input: ["text"] },
        limit: { context: 128_000 },
      })
      expect(acmeGateway.state.requests.map((request) => request.url.pathname)).toEqual([
        "/v1/model/info",
        "/model_group/info",
        "/v1/models",
      ])

      // A gateway in front of the proxy may answer every path with a plain list.
      for (const path of ["/v1/model/info", "/model_group/info", "/v1/models"])
        acmeGateway.state.replies.set(path, { status: 200, body: { data: [{ id: "chat" }] } })
      yield* reconfigure(litellm("all"))
      expect(yield* eventually(modelIDs, (ids) => ids.includes("chat"))).toEqual(["chat"])
      expect(acmeGateway.state.requests.slice(3).map((request) => request.url.pathname)).toEqual([
        "/v1/model/info",
        "/model_group/info",
        "/v1/models",
      ])
    }),
  )

  it.effect("reads LiteLLM's model group info next to a base URL with a path prefix", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      acmeGateway.state.replies.set("/proxy/model_group/info", {
        status: 200,
        body: { data: [{ model_group: "glm", providers: ["openai"], mode: "chat" }] },
      })
      yield* configure({
        providers: {
          "acme-ai": acme(acmeGateway.origin, {
            settings: { baseURL: `${acmeGateway.origin}/proxy/v1/` },
            discovery: { format: "litellm" },
          }),
        },
      })
      yield* install()

      yield* discovered("glm")
      expect(acmeGateway.state.requests.map((request) => request.url.pathname)).toEqual([
        "/proxy/v1/model/info",
        "/proxy/model_group/info",
      ])
    }),
  )

  it.effect("keeps the last list while LiteLLM's model group info is unavailable", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      acmeGateway.state.replies.set("/model_group/info", {
        status: 200,
        body: { data: [{ model_group: "glm", providers: ["openai"], mode: "chat" }] },
      })
      yield* configure({ providers: { "acme-ai": acme(acmeGateway.origin, { discovery: { format: "litellm" } }) } })
      yield* install()
      yield* discovered("glm")

      acmeGateway.state.replies.set("/model_group/info", { status: 503, body: { error: { message: "unavailable" } } })
      const sent = acmeGateway.state.requests.length
      yield* TestClock.adjust("10 minutes")
      // The shared cache retries a 503 three times before keeping its last good value.
      yield* advance(() => acmeGateway.state.requests.length - sent >= 8)
      yield* drain
      // The plain list would name other models, without what the model group info says about them.
      expect(acmeGateway.state.requests.slice(sent).map((request) => request.url.pathname)).not.toContain("/v1/models")
      expect(yield* modelIDs).toEqual(["glm"])
    }),
  )

  it.effect("never asks another host for LiteLLM's model group info", () =>
    Effect.gen(function* () {
      const urls: string[] = []
      const http = HttpClient.make((request) =>
        Effect.sync(() => {
          urls.push(request.url)
          return HttpClientResponse.fromWeb(request, Response.json({}, { status: 404 }))
        }),
      )
      // A host named like the version path that the model group info sits outside of.
      yield* configure({
        providers: {
          "acme-ai": acme("https://v1", { settings: { baseURL: "https://v1" }, discovery: { format: "litellm" } }),
        },
      })
      yield* install().pipe(Effect.provideService(HttpClient.HttpClient, http))
      yield* drain

      expect(urls).toEqual(["https://v1/v1/model/info", "https://v1/model_group/info", "https://v1/models"])
    }),
  )

  it.effect("asks for a new key when LiteLLM refuses it on every list", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      const credentials = yield* Credential.Service
      const integrations = yield* Integration.Service
      for (const path of ["/v1/model/info", "/model_group/info"])
        acmeGateway.state.replies.set(path, { status: 401, body: { error: { message: "invalid key" } } })
      acmeGateway.state.replies.set("/v1/models", { status: 403, body: { error: { message: "invalid key" } } })
      yield* configure({
        providers: {
          "acme-ai": acme(acmeGateway.origin, { discovery: { format: "litellm" }, models: { pinned: {} } }),
        },
      })
      yield* credentials.create({
        integrationID: Integration.ID.make("acme-ai"),
        value: Credential.Key.make({ type: "key", key: "sk-revoked" }),
      })
      yield* install()

      const integration = yield* eventually(integrations.get(Integration.ID.make("acme-ai")), (value) =>
        Boolean(value?.connections.some((connection) => "status" in connection && connection.status !== undefined)),
      )
      expect(integration?.connections[0]).toMatchObject({
        status: { status: "needs_auth", message: "The gateway refused to list models (HTTP 403)" },
      })
      // The plain list is asked last, once, and its refusal is the one that counts.
      expect(acmeGateway.state.requests.map((request) => request.url.pathname)).toEqual([
        "/v1/model/info",
        "/model_group/info",
        "/v1/models",
      ])
      expect(yield* modelIDs).toEqual(["pinned"])
    }),
  )

  it.effect("refreshes models ten minutes after each response", () =>
    Effect.gen(function* () {
      let requests = 0
      const http = HttpClient.make((request) =>
        Effect.gen(function* () {
          const id = `model-${++requests}`
          yield* Effect.sleep("125 millis")
          return HttpClientResponse.fromWeb(request, Response.json({ data: [{ id }] }))
        }),
      )
      yield* configure({ providers: { "acme-ai": acme("https://gateway.test") } })
      yield* install().pipe(Effect.provideService(HttpClient.HttpClient, http))
      yield* drain
      expect(yield* modelIDs).toEqual(["model-1"])

      for (const id of ["model-2", "model-3"]) {
        yield* TestClock.adjust("10 minutes")
        yield* drain
        expect(yield* modelIDs).toEqual([id])
      }
    }),
  )

  it.effect("keeps the last list while the gateway is unavailable", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      yield* configure({ providers: { "acme-ai": acme(acmeGateway.origin) } })
      yield* install()
      yield* eventually(modelIDs, (ids) => ids.length === 4)
      const before = yield* modelIDs

      acmeGateway.state.replies.set("/v1/models", { status: 502, body: { error: { message: "bad gateway" } } })
      const sent = acmeGateway.state.requests.length
      yield* TestClock.adjust("10 minutes")
      // The shared cache retries a 502 three times before keeping its last good value.
      yield* advance(() => acmeGateway.state.requests.length - sent >= 4)
      yield* drain
      expect(yield* modelIDs).toEqual(before)
    }),
  )

  it.effect("asks for a new key when the gateway refuses it, keeping configured models", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      const credentials = yield* Credential.Service
      const integrations = yield* Integration.Service
      acmeGateway.state.replies.set("/v1/models", { status: 401, body: { error: { message: "invalid key" } } })
      yield* configure({ providers: { "acme-ai": acme(acmeGateway.origin, { models: { pinned: {} } }) } })
      yield* credentials.create({
        integrationID: Integration.ID.make("acme-ai"),
        value: Credential.Key.make({ type: "key", key: "sk-revoked" }),
      })
      yield* install()

      const integration = yield* eventually(integrations.get(Integration.ID.make("acme-ai")), (value) =>
        Boolean(value?.connections.some((connection) => "status" in connection && connection.status !== undefined)),
      )
      expect(integration?.connections[0]).toMatchObject({
        status: { status: "needs_auth", message: "The gateway refused to list models (HTTP 401)" },
      })
      expect(yield* modelIDs).toEqual(["pinned"])

      acmeGateway.state.replies.delete("/v1/models")
      yield* credentials.create({
        integrationID: Integration.ID.make("acme-ai"),
        value: Credential.Key.make({ type: "key", key: "sk-new" }),
      })
      yield* discovered("openai/gpt-6-astra")
    }),
  )

  it.effect("asks for a new key when the gateway refuses one that worked", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      const credentials = yield* Credential.Service
      const integrations = yield* Integration.Service
      const connect = (key: string) =>
        credentials.create({
          integrationID: Integration.ID.make("acme-ai"),
          value: Credential.Key.make({ type: "key", key }),
        })
      yield* configure({ providers: { "acme-ai": acme(acmeGateway.origin, { models: { pinned: {} } }) } })
      yield* connect("sk-key")
      yield* install()
      yield* discovered("openai/gpt-6-astra")

      acmeGateway.state.replies.set("/v1/models", { status: 401, body: { error: { message: "invalid key" } } })
      yield* TestClock.adjust("10 minutes")
      const connection = yield* eventually(
        integrations.get(Integration.ID.make("acme-ai")).pipe(Effect.map((integration) => integration?.connections[0])),
        (value) => value !== undefined && "status" in value && value.status !== undefined,
      )
      expect(connection).toMatchObject({
        status: { status: "needs_auth", message: "The gateway refused to list models (HTTP 401)" },
      })
      // The last list isn't kept for a refused key, as the gateway would refuse its chat too.
      expect(yield* eventually(modelIDs, (ids) => ids.length === 1)).toEqual(["pinned"])

      acmeGateway.state.replies.delete("/v1/models")
      yield* connect("sk-new")
      yield* discovered("openai/gpt-6-astra")
    }),
  )

  it.effect("publishes a healthy gateway's models while another request is still pending", () =>
    Effect.gen(function* () {
      const healthy = yield* gateway
      const slow = yield* gateway
      const pending = Promise.withResolvers<Reply>()
      healthy.state.list = [{ id: "ready" }]
      slow.state.replies.set("/v1/models", pending.promise)
      yield* configure({ providers: { "acme-ai": acme(healthy.origin), slow: acme(slow.origin) } })
      yield* install()

      yield* eventually(modelIDs, (ids) => ids.includes("ready") && slow.state.requests.length === 1)
      slow.state.replies.set("/v1/models", { status: 200, body: { data: [{ id: "late" }] } })
      pending.resolve({ status: 503, body: {} })
      yield* advance(() => slow.state.requests.length === 2)
      const models = yield* Model.Service
      yield* eventually(models.get(Provider.ID.make("slow"), Model.ID.make("late")), (model) => model !== undefined)
      expect(yield* modelIDs).toEqual(["ready"])
      expect(healthy.state.requests).toHaveLength(1)
    }),
  )

  it.effect("ignores late lists after discovery changes or is removed", () =>
    Effect.gen(function* () {
      const old = yield* gateway
      const current = yield* gateway
      const pending = Promise.withResolvers<Reply>()
      old.state.replies.set("/v1/models", pending.promise)
      current.state.list = [{ id: "current" }]
      yield* configure({ providers: { "acme-ai": acme(old.origin), other: acme(old.origin) } })
      yield* install()
      yield* eventually(
        Effect.sync(() => old.state.requests.length),
        (count) => count === 2,
      )

      yield* reconfigure({
        providers: { "acme-ai": acme(current.origin), other: { settings: { baseURL: old.origin } } },
      })
      yield* discovered("current")
      pending.resolve({ status: 200, body: { data: [{ id: "stale" }] } })
      yield* drain
      expect(yield* modelIDs).toEqual(["current"])
      const models = yield* Model.Service
      expect(yield* models.get(Provider.ID.make("other"), Model.ID.make("stale"))).toBeUndefined()
    }),
  )

  it.effect("clears another gateway's list when the base URL changes", () =>
    Effect.gen(function* () {
      const first = yield* gateway
      const second = yield* gateway
      second.state.list = [{ id: "second-model" }]
      yield* configure({ providers: { "acme-ai": acme(first.origin) } })
      yield* install()
      yield* eventually(modelIDs, (ids) => ids.length === 4)

      yield* reconfigure({ providers: { "acme-ai": acme(second.origin) } })
      // Never the two lists mixed: the first gateway's models go before the second's list loads.
      expect(yield* eventually(modelIDs, (ids) => ids.includes("second-model"))).toEqual(["second-model"])
    }),
  )

  it.effect("leaves gateways that discover in their own plugin alone", () =>
    Effect.gen(function* () {
      const acmeGateway = yield* gateway
      yield* configure({ providers: { litellm: acme(acmeGateway.origin) } })
      yield* install()
      yield* drain

      expect(acmeGateway.state.requests).toEqual([])
    }),
  )
})
