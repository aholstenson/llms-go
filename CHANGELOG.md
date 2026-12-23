# Changelog

## [0.17.0](https://github.com/aholstenson/llms-go/compare/v0.16.0...v0.17.0) (2026-12-23)


### Features

* Update model data to 2026-12-23 ([e7bd107](https://github.com/aholstenson/llms-go/commit/e7bd10736150c47a879bd31328e9580d4d33e823))


### Bug Fixes

* Keep signed Mistral reasoning intact across turns ([1c141dd](https://github.com/aholstenson/llms-go/commit/1c141dd0778fb30f820fce0a2d6fd32430923556))
* Retry server errors that providers send inside a stream ([6001186](https://github.com/aholstenson/llms-go/commit/6001186777957d1f98328996fc1361786695f342))

## [0.16.0](https://github.com/aholstenson/llms-go/compare/v0.15.0...v0.16.0) (2026-12-11)


### Features

* Add DeepSeek as a provider ([d44037b](https://github.com/aholstenson/llms-go/commit/d44037b5bbaac4736273be71d349c25337b829cc))
* Add Mistral as a provider ([ba31853](https://github.com/aholstenson/llms-go/commit/ba31853f0ed7ed8d184d71b88ad957fe69e0bc89))
* Add Z.ai and Zhipu GLM as providers ([443f37e](https://github.com/aholstenson/llms-go/commit/443f37eb9a87a6c012e7a6112d48712f89ae4c43))
* Repair and check response schemas for strict modes ([1fc4521](https://github.com/aholstenson/llms-go/commit/1fc452119f46eb5fe539608fefc0c57a830aa2ad))
* Report refused requests with the provider's code and message ([2e8ba4d](https://github.com/aholstenson/llms-go/commit/2e8ba4dc71dbb20d9e3bdf0e0f1be305b85fd93d))
* Support any OpenAI-compatible provider ([a437e7e](https://github.com/aholstenson/llms-go/commit/a437e7e040d4b99300d7d442b83f4b6b6a77fb75))


### Bug Fixes

* Handle cut streams and loose tool calls in compat APIs ([91cc023](https://github.com/aholstenson/llms-go/commit/91cc0238b743a090808e444e31523560e43c2931))
* Send a proxy its own key when it reuses a provider name ([f8619f1](https://github.com/aholstenson/llms-go/commit/f8619f1b735a08289c2f50d7a91a7b189428c2db))

## [0.15.0](https://github.com/aholstenson/llms-go/compare/v0.14.0...v0.15.0) (2026-11-17)


### Features

* Record metrics for every call with one Manager option ([9c7ea10](https://github.com/aholstenson/llms-go/commit/9c7ea10ed9a932fd787369bc4ce2d3e5de08e2de))
* Update model metadata ([edaa85b](https://github.com/aholstenson/llms-go/commit/edaa85bbebe32f8ba31a747fdff76dc1e7f25839))

## [0.14.0](https://github.com/aholstenson/llms-go/compare/v0.13.0...v0.14.0) (2026-11-11)


### Features

* Retry streams that end without a final response ([193ada9](https://github.com/aholstenson/llms-go/commit/193ada959ef80c5cd44f56bbce4e21cf2d1b198f))

## [0.13.0](https://github.com/aholstenson/llms-go/compare/v0.12.0...v0.13.0) (2026-11-07)


### Features

* Check attachments before sending and support passing file names ([3d9aa93](https://github.com/aholstenson/llms-go/commit/3d9aa93f924963ce39f112056448bc4df976a494))
* Detect dead HTTP/2 connections to providers and retry them ([0de2163](https://github.com/aholstenson/llms-go/commit/0de216346ae9716a661dd9436a596aff4d130716))
* Update model metadata ([fc98978](https://github.com/aholstenson/llms-go/commit/fc989785293376f38af1e14dd5048e4424f1bf09))

## [0.12.0](https://github.com/aholstenson/llms-go/compare/v0.11.0...v0.12.0) (2026-11-05)


### Features

* Let agent loops continue after a provider blocks a turn for content policy ([76d1985](https://github.com/aholstenson/llms-go/commit/76d19858a8e8fec7e02f507373215225a5050fbb))
* Update Anthropic library to v2 ([de71928](https://github.com/aholstenson/llms-go/commit/de719285b67175131bbf3d989086a42e833ebba6))
* Update go-openrouter library to v1.8.0 ([10db24e](https://github.com/aholstenson/llms-go/commit/10db24ed74c1a616cca0c8f75d1aced4e44cfa8c))
* Update Google GenAI library to v1.77.0 ([0c73711](https://github.com/aholstenson/llms-go/commit/0c737114c94f492c0bd3b1c4bc8ce553f1be8127))
* Update OpenAI library to v3 ([f7ebd2b](https://github.com/aholstenson/llms-go/commit/f7ebd2b93bff4271efd8e8899da90572d0ab047f))


### Bug Fixes

* Retry requests that fail with certain 5xx errors ([f3f58bf](https://github.com/aholstenson/llms-go/commit/f3f58bf512668082d66f651ed9a33ee26ed9361d))

## [0.11.0](https://github.com/aholstenson/llms-go/compare/v0.10.1...v0.11.0) (2026-10-13)


### Features

* New Gemini models use thinking level and no temperature ([58cc9ff](https://github.com/aholstenson/llms-go/commit/58cc9ff298022e4c4eac766f4cda2969f920ea4e))
* Update model metadata ([3a0fbf7](https://github.com/aholstenson/llms-go/commit/3a0fbf70f9bd92deea441a967837e3d1d4061e0b))

## [0.10.1](https://github.com/aholstenson/llms-go/compare/v0.10.0...v0.10.1) (2026-10-05)


### Bug Fixes

* Report a failed generation for OpenRouter instead of returning a cut-off answer ([2aacacd](https://github.com/aholstenson/llms-go/commit/2aacacd4e1e06ae7fda93669033fa46bbe8fae1a))
* Retry OpenAI and Anthropic overloads that arrive inside an open stream ([a6bbe3a](https://github.com/aholstenson/llms-go/commit/a6bbe3aacb0a7d571daa99a037502ea4392070ed))

## [0.10.0](https://github.com/aholstenson/llms-go/compare/v0.9.0...v0.10.0) (2026-09-29)


### Features

* Update model metadata ([001f42b](https://github.com/aholstenson/llms-go/commit/001f42b084a37fb17175383c67418f69c5d1e9be))

## [0.9.0](https://github.com/aholstenson/llms-go/compare/v0.8.0...v0.9.0) (2026-09-23)


### Features

* Ability to detect when an answer is stalled ([aab443c](https://github.com/aholstenson/llms-go/commit/aab443c689cd8f3ff4e9c2537de207447b846c06))
* Improve model info loading, price calculation and effort selection ([d67cb53](https://github.com/aholstenson/llms-go/commit/d67cb53b2cc938f07ea271a530b02a1b56fff5cf))

## [0.8.0](https://github.com/aholstenson/llms-go/compare/v0.7.0...v0.8.0) (2026-09-09)


### Features

* Notify support for retries ([a248d98](https://github.com/aholstenson/llms-go/commit/a248d9826e6a9550afa43d7172139c1610261498))

## [0.7.0](https://github.com/aholstenson/llms-go/compare/v0.6.1...v0.7.0) (2026-08-28)


### Features

* Update model metadata ([b629414](https://github.com/aholstenson/llms-go/commit/b6294149bc09415d2cd7af79eefdc99a83536ec5))

## [0.6.1](https://github.com/aholstenson/llms-go/compare/v0.6.0...v0.6.1) (2026-08-10)


### Bug Fixes

* Use adaptive thinking for Claude 5 family models ([05ce5f2](https://github.com/aholstenson/llms-go/commit/05ce5f224b012824cc2c2f15adc4683ba36c1e3f))

## [0.6.0](https://github.com/aholstenson/llms-go/compare/v0.5.0...v0.6.0) (2026-08-04)


### Features

* Support supplying custom credentials to models ([4a7cb98](https://github.com/aholstenson/llms-go/commit/4a7cb982742070dbd86b2d1cc486b904fc83c4f2))
* Update model metadata ([2360471](https://github.com/aholstenson/llms-go/commit/2360471e10132c42b4082d163b90f1060df6d22f))

## [0.5.0](https://github.com/aholstenson/llms-go/compare/v0.4.0...v0.5.0) (2026-06-24)


### Features

* Add session snapshot support ([4d06cbb](https://github.com/aholstenson/llms-go/commit/4d06cbbba50cb9ba5b4a3b54ec282826eecc689f))
* Support for returning images and binary data for tool calls ([154baac](https://github.com/aholstenson/llms-go/commit/154baac2be359621ac0a7f026958521f5af7ec60))

## [0.4.0](https://github.com/aholstenson/llms-go/compare/v0.3.0...v0.4.0) (2026-06-04)


### Features

* Account for partial usage when models error ([d8e4631](https://github.com/aholstenson/llms-go/commit/d8e4631a115bdd7768d4105e5504a3296c72e435))
* Improve error messages from models ([9fd0d86](https://github.com/aholstenson/llms-go/commit/9fd0d860918f820cfee67bdb80da098357e24d68))


### Bug Fixes

* Always use streaming mode for Anthropic to avoid refusals due to request size ([3d2a70c](https://github.com/aholstenson/llms-go/commit/3d2a70cfa35dc64f36a70e66c8a46430d001e128))
* **anthropic:** Fix edge case with tool result caching ([292f5d3](https://github.com/aholstenson/llms-go/commit/292f5d39eb20ccd5beff872a28362e26030cb45d))
* Don't leak stale Retry-After into UnavailableError ([47d7cc7](https://github.com/aholstenson/llms-go/commit/47d7cc70ee2e5e2d8534bb3cbf5226e3c966ec3b))
* **google:** Don't leak messages in error logs ([5953299](https://github.com/aholstenson/llms-go/commit/5953299cdf5e38e8078c01755ac35c1cda0f9820))
* **jsonstream:** Always flush sub-parser at end of streaming string ([e0bb494](https://github.com/aholstenson/llms-go/commit/e0bb4946d51b9de96906eedb3bd2c771d34f6fdb))
* **jsonstream:** Propagate errors from sub-parsers ([fa1abfa](https://github.com/aholstenson/llms-go/commit/fa1abfa684cae5a63629e559dcff5b1499ae31be))

## [0.3.0](https://github.com/aholstenson/llms-go/compare/v0.2.0...v0.3.0) (2026-05-22)


### Features

* Add WithReasoningEffort as the main way of controlling thinking ([9442bd8](https://github.com/aholstenson/llms-go/commit/9442bd87734496444960bfd939124b6747b6cfa6))

## [0.2.0](https://github.com/aholstenson/llms-go/compare/v0.1.0...v0.2.0) (2026-05-22)


### Features

* Add StreamingEventToolError event ([deed93a](https://github.com/aholstenson/llms-go/commit/deed93a43439f5f9fbdfac1257bb750e1fdd4c29))
* Improve accounting of cache write tokens ([84454c6](https://github.com/aholstenson/llms-go/commit/84454c639c0255fd1ddc98a173a1fd1ea150d66f))
* Unify how input vs cached tokens are calculated ([6115fb1](https://github.com/aholstenson/llms-go/commit/6115fb1487af0964f99268df6ef288cff7065d84))
